import numpy as np

QB = 32
Q = 1 << QB
MASK = Q - 1
MU = Q // 8


def _center(x):
    x = x & MASK
    return np.where(x >= Q // 2, x - Q, x)


class TFHE:
    def __init__(self, n=100, N=512, bg_bits=10, l=3, ks_t=15,
                 sigma_lwe=2 ** 12, sigma_bk=2 ** 6, sigma_ks=2 ** 12, seed=None):
        self.n, self.N, self.bg_bits, self.l, self.ks_t = n, N, bg_bits, l, ks_t
        self.Bg = 1 << bg_bits
        self.s_lwe, self.s_bk, self.s_ks = sigma_lwe, sigma_bk, sigma_ks
        self.rng = np.random.default_rng(seed)
        self.bootstrap_count = 0

    def _gauss(self, sigma, size):
        return np.rint(self.rng.normal(0, sigma, size)).astype(np.int64)

    def _unif(self, size):
        return self.rng.integers(0, Q, size, dtype=np.int64)

    def _pmul(self, a, b):
        """Negacyclic polynomial product mod (X^N+1, 2^32). int64 wrap-around is harmless
        because we only need the result mod 2^32 (a divides 2^64)."""
        full = np.convolve(a, b)
        res = full[: self.N].copy()
        res[: self.N - 1] -= full[self.N:]
        return res

    def _mul_xk(self, p, k):
        """Multiply polynomial p by X^k in Z[X]/(X^N+1), k in [0, 2N)."""
        N, k = self.N, k % (2 * self.N)
        if k >= N:
            p, k = -p, k - N
        return np.concatenate([-p[N - k:], p[: N - k]]) if k else p.copy()

    def _decompose(self, poly):
        """Signed gadget decomposition into l digits in [-Bg/2, Bg/2)."""
        bb, l = self.bg_bits, self.l
        off = sum((self.Bg // 2) << (QB - j * bb) for j in range(1, l + 1)) + (1 << (QB - l * bb - 1))
        x = (poly + off) & MASK
        return np.stack([((x >> (QB - j * bb)) & (self.Bg - 1)) - self.Bg // 2 for j in range(1, l + 1)])

    def keygen(self):
        n, N, l, t = self.n, self.N, self.l, self.ks_t
        self.s = self.rng.integers(0, 2, n, dtype=np.int64)       # LWE secret (client only)
        self.z = self.rng.integers(0, 2, N, dtype=np.int64)       # ring secret (client only)
        # --- bootstrapping key: RGSW(s_i) for every secret bit (given to the cloud)
        self.bk = [self._rgsw_encrypt(int(si)) for si in self.s]
        # --- key-switching key: KS[i][j] = LWE_s( z_i * Q / 2^(j+1) )   (given to the cloud)
        a = self._unif((N, t, n))
        msg = self.z[:, None] * (1 << (QB - 1 - np.arange(t)))[None, :]
        b = (a @ self.s + msg + self._gauss(self.s_ks, (N, t))) & MASK
        self.ks_a, self.ks_b = a, b

    def _rlwe_encrypt(self, m):
        a = self._unif(self.N)
        b = (self._pmul(a, self.z) + self._gauss(self.s_bk, self.N) + m) & MASK
        return a, b

    def _rgsw_encrypt(self, bit):
        rows_a, rows_b = [], []
        zero = np.zeros(self.N, dtype=np.int64)
        for part in (0, 1):
            for i in range(self.l):
                a, b = self._rlwe_encrypt(zero)
                g = bit * (Q >> (self.bg_bits * (i + 1)))
                if part == 0:
                    a = a.copy(); a[0] = (a[0] + g) & MASK
                else:
                    b = b.copy(); b[0] = (b[0] + g) & MASK
                rows_a.append(a); rows_b.append(b)
        return np.array(rows_a), np.array(rows_b)

    def _external_product(self, rgsw, rlwe):
        """RGSW(m) [x] RLWE(mu) -> RLWE(m*mu): decompose the RLWE ct, multiply with the rows."""
        ra, rb = rgsw
        d = np.concatenate([self._decompose(rlwe[0]), self._decompose(rlwe[1])])
        out_a = np.zeros(self.N, dtype=np.int64)
        out_b = np.zeros(self.N, dtype=np.int64)
        for k in range(2 * self.l):
            out_a += self._pmul(d[k], ra[k])
            out_b += self._pmul(d[k], rb[k])
        return out_a & MASK, out_b & MASK

    def encrypt(self, bit):
        a = self._unif(self.n)
        e = int(self._gauss(self.s_lwe, 1)[0])
        b = (int(a @ self.s) + (MU if bit else -MU) + e) & MASK
        return np.append(a, b)

    def phase(self, ct):
        return int(_center(np.array([ct[-1] - int(ct[:-1] @ self.s)]))[0])

    def decrypt(self, ct):
        return int(self.phase(ct) > 0)

    def noise(self, ct):
        """|phase - (+-Q/8)| : distance from the ideal value. Decoding fails if >= Q/8."""
        p = self.phase(ct)
        return abs(p - (MU if p > 0 else -MU))

    def bootstrap(self, ct, offset=0, test_value=MU):
        """Return a fresh LWE ct of sign(phase(ct)+offset) (+-test_value) with reset noise."""
        N, n = self.N, self.n
        ct = ct.copy()
        ct[-1] = (ct[-1] + offset) & MASK
        a, b = ct[:-1], int(ct[-1])

        abar = ((a * (2 * N) + Q // 2) >> QB) % (2 * N)
        bbar = ((b * (2 * N) + Q // 2) >> QB) % (2 * N)

        v = np.full(N, test_value, dtype=np.int64)
        acc = (np.zeros(N, dtype=np.int64), self._mul_xk(v, 2 * N - bbar))
        for i in range(n):
            if abar[i] == 0:
                continue
            da = (self._mul_xk(acc[0], int(abar[i])) - acc[0]) & MASK
            db = (self._mul_xk(acc[1], int(abar[i])) - acc[1]) & MASK
            pa, pb = self._external_product(self.bk[i], (da, db))
            acc = ((acc[0] + pa) & MASK, (acc[1] + pb) & MASK)

        ea = np.empty(N, dtype=np.int64)
        ea[0] = acc[0][0]
        ea[1:] = -acc[0][:0:-1]
        eb = int(acc[1][0])
        
        t = self.ks_t
        x = (ea + (1 << (QB - t - 1))) & MASK
        bits = np.stack([(x >> (QB - 1 - j)) & 1 for j in range(t)], axis=1)
        out_a = -(bits[:, :, None] * self.ks_a).sum(axis=(0, 1))
        out_b = eb - int((bits * self.ks_b).sum())
        self.bootstrap_count += 1
        return np.append(out_a & MASK, out_b & MASK)

    def NOT(self, c):
        return (-c) & MASK

    def NAND(self, c1, c2):
        return self.bootstrap((-c1 - c2) & MASK, offset=MU)

    def AND(self, c1, c2):
        return self.bootstrap((c1 + c2) & MASK, offset=-MU)

    def OR(self, c1, c2):
        return self.bootstrap((c1 + c2) & MASK, offset=MU)

    def XOR(self, c1, c2):
        return self.bootstrap((2 * (c1 + c2)) & MASK, offset=Q // 4)
