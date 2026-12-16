import secrets
import numpy as np


class Ciphertext:
    def __init__(self, c, level, scale):
        self.c, self.level, self.scale = c, level, scale


class CKKS:
    def __init__(self, n=512, scale_bits=40, q0_bits=60, levels=4, sigma=3.2):
        assert n & (n - 1) == 0
        self.n, self.slots, self.L, self.sigma = n, n // 2, levels, sigma
        self.delta = 1 << scale_bits
        self.q = [(1 << q0_bits) * self.delta ** l for l in range(levels + 1)]
        self.P = self.q[levels]
        pw = np.array([pow(5, j, 2 * n) for j in range(self.slots)], dtype=np.int64)
        e = (pw[:, None] * np.arange(n, dtype=np.int64)[None, :]) % (2 * n)
        self.V = np.exp(1j * np.pi * e / n)
        self.sk = self.pk = self.rlk = None
        self.gks = {}

    @staticmethod
    def _cen(a, mod):
        return np.where(a > (mod >> 1), a - mod, a)

    def _pmul_exact(self, a, b):
        full = np.convolve(a, b)
        res = full[: self.n].copy()
        res[: self.n - 1] -= full[self.n:]
        return res

    def _pmul(self, a, b, mod):
        return self._pmul_exact(self._cen(a % mod, mod), self._cen(b % mod, mod)) % mod

    def _uniform(self, mod):
        return np.array([secrets.randbelow(mod) for _ in range(self.n)], dtype=object)

    def _ternary(self):
        return np.array([secrets.randbelow(3) - 1 for _ in range(self.n)], dtype=object)

    def _gauss(self):
        rng = np.random.default_rng(secrets.randbits(64))
        return np.array([int(round(x)) for x in rng.normal(0, self.sigma, self.n)], dtype=object)

    def _automorph(self, a, k):
        """a(X) -> a(X^k) in Z[X]/(X^n+1)."""
        idx = (np.arange(self.n) * k) % (2 * self.n)
        out = np.empty(self.n, dtype=object)
        out[idx % self.n] = np.where(idx >= self.n, -a, a)
        return out

    @staticmethod
    def _rdiv(x, d):
        return (2 * x + d) // (2 * d)

    def encode(self, z, scale=None):
        """Complex/real vector (<= n/2 values) -> integer polynomial  round(scale * m(x))."""
        scale = scale or self.delta
        v = np.zeros(self.slots, dtype=complex)
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        v[: len(z)] = z
        if len(z) == 1:
            v[:] = z[0]
        m = (2.0 / self.n) * np.real(self.V.conj().T @ v) * scale
        return np.array([int(round(x)) for x in m], dtype=object)

    def decode(self, m, scale):
        return (self.V @ np.array([float(x) for x in m])) / float(scale)

    def _ksk(self, target):
        M = self.P * self.q[self.L]
        a, e = self._uniform(M), self._gauss()
        b = (-self._pmul(a, self.sk, M) + e + self.P * target) % M
        return b, a

    def keygen(self, rotations=None):
        self.sk = self._ternary()
        qL = self.q[self.L]
        a, e = self._uniform(qL), self._gauss()
        self.pk = ((-self._pmul(a, self.sk, qL) + e) % qL, a)
        self.rlk = self._ksk(self._pmul_exact(self.sk, self.sk))
        if rotations is None:
            rotations, r = [], 1
            while r < self.slots:
                rotations.append(r); r *= 2
        for r in rotations:
            k = pow(5, r, 2 * self.n)
            self.gks[r] = (k, self._ksk(self._automorph(self.sk, k)))

    def encrypt(self, z):
        q = self.q[self.L]
        m = self.encode(z)
        u, e1, e2 = self._ternary(), self._gauss(), self._gauss()
        p0, p1 = self.pk
        c0 = (self._pmul(p0, u, q) + e1 + m) % q
        c1 = (self._pmul(p1, u, q) + e2) % q
        return Ciphertext([c0, c1], self.L, self.delta)

    def decrypt(self, ct):
        q = self.q[ct.level]
        m = self._cen((ct.c[0] + self._pmul(ct.c[1], self.sk, q)) % q, q)
        return self.decode(m, ct.scale)

    def mod_down(self, ct, level):
        """Drop to a lower level (just reduce mod the smaller modulus; scale unchanged)."""
        assert level <= ct.level
        q = self.q[level]
        return Ciphertext([c % q for c in ct.c], level, ct.scale)

    def rescale(self, ct):
        """Divide by D: scale D^2 -> D, modulus q_l -> q_{l-1}.  Consumes one level."""
        if ct.level == 0:
            raise ValueError("out of levels: no more multiplications possible (would need bootstrapping)")
        q, qn = self.q[ct.level], self.q[ct.level - 1]
        c = [self._rdiv(self._cen(x, q), self.delta) % qn for x in ct.c]
        return Ciphertext(c, ct.level - 1, ct.scale // self.delta)

    def _align(self, a, b):
        l = min(a.level, b.level)
        return self.mod_down(a, l), self.mod_down(b, l)

    def add(self, a, b):
        a, b = self._align(a, b)
        assert a.scale == b.scale, "scales differ"
        q = self.q[a.level]
        return Ciphertext([(x + y) % q for x, y in zip(a.c, b.c)], a.level, a.scale)

    def sub(self, a, b):
        a, b = self._align(a, b)
        assert a.scale == b.scale
        q = self.q[a.level]
        return Ciphertext([(x - y) % q for x, y in zip(a.c, b.c)], a.level, a.scale)

    def add_plain(self, a, z):
        q = self.q[a.level]
        return Ciphertext([(a.c[0] + self.encode(z, a.scale)) % q, a.c[1]], a.level, a.scale)

    def mul_plain(self, a, z, rescale=True):
        """Multiply by a plaintext scalar or vector (cheap: no relinearisation)."""
        q = self.q[a.level]
        m = self.encode(z, self.delta)
        if np.ndim(z) == 0:
            s = int(round(complex(z).real * self.delta))
            c = [(x * s) % q for x in a.c]
        else:
            c = [self._pmul(x, m, q) for x in a.c]
        out = Ciphertext(c, a.level, a.scale * self.delta)
        return self.rescale(out) if rescale else out

    def _switch(self, d, key, level):
        """round(d * key / P) mod q_level  for a polynomial d (the key-switching core)."""
        q, M = self.q[level], self.P * self.q[level]
        d = self._cen(d % q, q)
        out = []
        for kc in key:
            kc = self._cen(kc % M, M)
            out.append(self._rdiv(self._pmul_exact(d, kc), self.P) % q)
        return out

    def mul(self, a, b, rescale=True):
        a, b = self._align(a, b)
        q = self.q[a.level]
        A = [self._cen(x, q) for x in a.c]
        B = [self._cen(x, q) for x in b.c]
        d0 = self._pmul_exact(A[0], B[0]) % q
        d1 = (self._pmul_exact(A[0], B[1]) + self._pmul_exact(A[1], B[0])) % q
        d2 = self._pmul_exact(A[1], B[1]) % q
        r0, r1 = self._switch(d2, self.rlk, a.level)
        out = Ciphertext([(d0 + r0) % q, (d1 + r1) % q], a.level, a.scale * b.scale)
        return self.rescale(out) if rescale else out

    def rotate(self, a, r):
        """Cyclic left rotation of the slot vector by r. Uses the Galois keys for powers of two,
        so any r is composed from at most log2(slots) basic rotations."""
        r %= self.slots
        bit = 1
        while r:
            if r & 1:
                a = self._rotate_key(a, bit)
            r >>= 1
            bit <<= 1
        return a

    def _rotate_key(self, a, r):
        k, key = self.gks[r]
        q = self.q[a.level]
        c0, c1 = self._automorph(a.c[0], k), self._automorph(a.c[1], k)
        s0, s1 = self._switch(c1, key, a.level)
        return Ciphertext([(c0 + s0) % q, s1 % q], a.level, a.scale)

    def sum_slots(self, a):
        """Total of all slots in every slot, using log2(slots) rotations."""
        r = 1
        while r < self.slots:
            a = self.add(a, self.rotate(a, r))
            r *= 2
        return a
