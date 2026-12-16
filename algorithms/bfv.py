import secrets
import numpy as np


class BFV:
    def __init__(self, n=1024, q_bits=100, t=65537, sigma=3.2, w_bits=20):
        assert n & (n - 1) == 0, "n must be a power of two"
        self.n, self.q, self.t, self.sigma = n, 1 << q_bits, t, sigma
        self.delta = self.q // t                 # scaling factor floor(q/t)
        self.w = 1 << w_bits                     # relinearisation base
        self.levels = -(-q_bits // w_bits)       # number of base-w digits of q
        self.sk = self.pk = self.rlk = None

    def _red(self, a):
        return np.array([int(x) % self.q for x in a], dtype=object)

    def _center(self, a):
        h = self.q // 2
        return np.array([int(x) - self.q if int(x) > h else int(x) for x in a], dtype=object)

    def _pmul_exact(self, a, b):
        """Exact (integer) product in Z[x]/(x^n+1); inputs are small signed/centered ints."""
        full = np.convolve(a, b)
        res = full[: self.n].copy()
        res[: self.n - 1] -= full[self.n:]
        return res

    def _pmul(self, a, b):
        return self._red(self._pmul_exact(self._center(a), self._center(b)))

    def _uniform(self):
        return np.array([secrets.randbelow(self.q) for _ in range(self.n)], dtype=object)

    def _ternary(self):
        return np.array([secrets.randbelow(3) - 1 for _ in range(self.n)], dtype=object)

    def _gauss(self):
        rng = np.random.default_rng(secrets.randbits(64))
        return np.array([int(round(x)) for x in rng.normal(0, self.sigma, self.n)], dtype=object)

    def keygen(self):
        s = self._ternary()
        a, e = self._uniform(), self._gauss()
        self.sk = s
        self.pk = (self._red(-(self._pmul(a, s) + e)), a)
        s2 = self._pmul_exact(s, s)
        self.rlk = []
        for i in range(self.levels):
            ai, ei = self._uniform(), self._gauss()
            b = self._red(-(self._pmul(ai, s) + ei) + (self.w ** i) * s2)
            self.rlk.append((b, ai))
        return self.pk

    def _encode(self, m):
        p = np.zeros(self.n, dtype=object)
        p[0] = int(m) % self.t
        return p

    def encrypt(self, m):
        u, e1, e2 = self._ternary(), self._gauss(), self._gauss()
        p0, p1 = self.pk
        c0 = self._red(self._pmul(p0, u) + e1 + self.delta * self._encode(m))
        c1 = self._red(self._pmul(p1, u) + e2)
        return [c0, c1]

    def decrypt(self, ct):
        acc, spow = ct[0], np.ones(self.n, dtype=object)
        for k in range(1, len(ct)):
            spow = self._pmul(spow, self._red(self.sk)) if k > 1 else self._red(self.sk)
            acc = self._red(acc + self._pmul(ct[k], spow))
        c = self._center(acc)[0]
        m = (round_div(c * self.t, self.q)) % self.t
        return m - self.t if m > self.t // 2 else m

    def noise_budget(self, ct):
        """Remaining noise budget in bits (<=0 means decryption is no longer correct)."""
        acc, spow = ct[0], np.ones(self.n, dtype=object)
        for k in range(1, len(ct)):
            spow = self._pmul(spow, self._red(self.sk)) if k > 1 else self._red(self.sk)
            acc = self._red(acc + self._pmul(ct[k], spow))
        ph = self._center(acc)
        m = round_div(ph[0] * self.t, self.q)
        expected = np.zeros(self.n, dtype=object)
        expected[0] = m * self.delta
        noise = max(abs(int(x)) for x in (ph - expected)) or 1
        return (self.delta // 2).bit_length() - noise.bit_length()

    # Homomorphic operations (these only need public material: the ciphertexts and, for multiply, the rlk)
    def add(self, a, b):
        n = max(len(a), len(b))
        z = np.zeros(self.n, dtype=object)
        a, b = a + [z] * (n - len(a)), b + [z] * (n - len(b))
        return [self._red(x + y) for x, y in zip(a, b)]

    def sub(self, a, b):
        return self.add(a, [self._red(-x) for x in b])

    def add_plain(self, a, m):
        return [self._red(a[0] + self.delta * self._encode(m)), a[1]]

    def mul_plain(self, a, m):
        """Multiply by a plaintext integer constant (cheap, little noise growth)."""
        m = int(m) % self.t
        m = m - self.t if m > self.t // 2 else m
        return [self._red(c * m) for c in a]

    def _scale_round(self, x):
        return np.array([round_div(int(v) * self.t, self.q) for v in x], dtype=object)

    def multiply(self, a, b, relin=True):
        assert len(a) == 2 and len(b) == 2, "relinearise before multiplying again"
        A = [self._center(x) for x in a]
        B = [self._center(x) for x in b]
        d0 = self._pmul_exact(A[0], B[0])
        d1 = self._pmul_exact(A[0], B[1]) + self._pmul_exact(A[1], B[0])
        d2 = self._pmul_exact(A[1], B[1])
        out = [self._red(self._scale_round(d)) for d in (d0, d1, d2)]
        return self.relinearize(out) if relin else out

    def relinearize(self, ct):
        """Shrink a 3-polynomial ciphertext back to 2 using the evaluation key."""
        if len(ct) == 2:
            return ct
        c0, c1, c2 = ct
        digits, rem = [], [int(x) for x in c2]
        for _ in range(self.levels):
            digits.append(np.array([x % self.w for x in rem], dtype=object))
            rem = [x // self.w for x in rem]
        for d, (b, a) in zip(digits, self.rlk):
            c0 = self._red(c0 + self._pmul(d, b))
            c1 = self._red(c1 + self._pmul(d, a))
        return [c0, c1]


def round_div(a, b):
    """Round-to-nearest integer division for (possibly negative) Python ints."""
    return (2 * a + b) // (2 * b)
