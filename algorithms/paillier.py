import math
import random
import secrets


def _is_probable_prime(n, rounds=40):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _random_prime(bits):
    while True:
        c = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if _is_probable_prime(c):
            return c


class PaillierPublicKey:
    def __init__(self, n):
        self.n = n
        self.n2 = n * n
        self.g = n + 1

    def encrypt(self, m):
        m %= self.n
        while True:
            r = secrets.randbelow(self.n - 1) + 1
            if math.gcd(r, self.n) == 1:
                break
        return ((1 + m * self.n) * pow(r, self.n, self.n2)) % self.n2

    # ---- operations the (untrusted) cloud can run, needs only the public key ----
    def add(self, c1, c2):
        return (c1 * c2) % self.n2

    def add_plain(self, c, k):
        return (c * (1 + (k % self.n) * self.n)) % self.n2

    def mul_plain(self, c, k):
        return pow(c, k % self.n, self.n2)


class PaillierPrivateKey:
    def __init__(self, pub, p, q):
        self.pub = pub
        self.lam = math.lcm(p - 1, q - 1)
        self.mu = pow(self._L(pow(pub.g, self.lam, pub.n2)), -1, pub.n)

    def _L(self, x):
        return (x - 1) // self.pub.n

    def decrypt(self, c):
        m = (self._L(pow(c, self.lam, self.pub.n2)) * self.mu) % self.pub.n
        # map to signed range so negative numbers work
        return m - self.pub.n if m > self.pub.n // 2 else m


def keygen(bits=1024):
    """`bits` is the size of n (each prime has bits/2). Use >=2048 for real security."""
    while True:
        p, q = _random_prime(bits // 2), _random_prime(bits // 2)
        if p != q and math.gcd(p * q, (p - 1) * (q - 1)) == 1:
            break
    pub = PaillierPublicKey(p * q)
    return pub, PaillierPrivateKey(pub, p, q)
