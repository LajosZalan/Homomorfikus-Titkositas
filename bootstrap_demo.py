import time
import numpy as np
from algorithms.tfhe import TFHE, MU, MASK, Q


def banner(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


lg = lambda x: np.log2(x + 1)
pct = lambda x: 100.0 * x / MU          # noise as % of the decoding limit Q/8

banner("Key generation (client)")
t0 = time.perf_counter()
fhe = TFHE()
fhe.keygen()
print(f"done in {time.perf_counter()-t0:.2f}s | decoding limit: noise < Q/8 = 2^{lg(MU):.0f}")

banner("1) Bootstrapping resets noise")
c = fhe.encrypt(1)
print(f"fresh ciphertext      : noise 2^{lg(fhe.noise(c)):5.1f} ({pct(fhe.noise(c)):5.1f}%) | decrypts to {fhe.decrypt(c)}")
# simulate the noise that piles up during a long computation (random error added to b)
rng = np.random.default_rng(0)
for label, mag in (("moderately noisy", 2 ** 27), ("almost unusable", 2 ** 28.5)):
    noisy = c.copy()
    noisy[-1] = (noisy[-1] + int(mag * 0.97)) & MASK     # push phase towards the Q/2 boundary side
    print(f"{label:22s}: noise 2^{lg(fhe.noise(noisy)):5.1f} ({pct(fhe.noise(noisy)):5.1f}%) | decrypts to {fhe.decrypt(noisy)}", end="")
    fresh = fhe.bootstrap(noisy)
    print(f"  --> bootstrapped: noise 2^{lg(fhe.noise(fresh)):5.1f} ({pct(fhe.noise(fresh)):4.1f}%) | decrypts to {fhe.decrypt(fresh)}")
overshoot = c.copy(); overshoot[-1] = (overshoot[-1] + int(MU * 3.4)) & MASK
print(f"noise 2^{lg(MU*3.4):.1f} > Q/8   : decrypts to {fhe.decrypt(overshoot)} (WRONG - information is lost, "
      "bootstrapping must happen BEFORE this point)")

banner("2) Gates on encrypted bits (the cloud only sees ciphertexts)")
print(" x y | NAND AND OR XOR   (decrypted by the client; NOT is free, no bootstrap)")
for x in (0, 1):
    for y in (0, 1):
        cx, cy = fhe.encrypt(x), fhe.encrypt(y)
        out = [fhe.decrypt(g(cx, cy)) for g in (fhe.NAND, fhe.AND, fhe.OR, fhe.XOR)]
        assert out == [1 - (x & y), x & y, x | y, x ^ y]
        print(f" {x} {y} |  {out[0]}    {out[1]}   {out[2]}   {out[3]}     NOT x = {fhe.decrypt(fhe.NOT(cx))}")

banner("3) Unlimited depth: a chain of 40 dependent gates (BFV died at depth 3)")
x = fhe.encrypt(1); y = fhe.encrypt(1); plain = 1
for d in range(1, 41):
    if d % 2:
        x, plain = fhe.NAND(x, y), 1 - (plain & 1)
    else:
        x, plain = fhe.XOR(x, y), plain ^ 1
    if d % 8 == 0 or d == 1:
        print(f"depth {d:2d}: noise 2^{lg(fhe.noise(x)):4.1f} = {pct(fhe.noise(x)):4.1f}% of limit (limit 2^{lg(MU):.0f}) | "
              f"decrypted {fhe.decrypt(x)} expected {plain} | {'OK' if fhe.decrypt(x) == plain else 'FAIL'}")
    assert fhe.decrypt(x) == plain

banner("4) Encrypted 4-bit ripple-carry adder (computed entirely on ciphertexts)")


def enc_int(v, bits=4):
    return [fhe.encrypt((v >> i) & 1) for i in range(bits)]


def dec_int(cs):
    return sum(fhe.decrypt(c) << i for i, c in enumerate(cs))


def full_adder(a, b, cin):
    axb = fhe.XOR(a, b)
    s = fhe.XOR(axb, cin)
    cout = fhe.OR(fhe.AND(a, b), fhe.AND(axb, cin))
    return s, cout


def add4(A, B):
    carry = fhe.encrypt(0)
    out = []
    for a, b in zip(A, B):
        s, carry = full_adder(a, b, carry)
        out.append(s)
    return out + [carry]


for u, v in ((11, 6), (15, 15), (9, 5)):
    t0 = time.perf_counter()
    res = dec_int(add4(enc_int(u), enc_int(v)))
    print(f"Enc({u:2d}) + Enc({v:2d}) = {res:2d}  (expected {u+v:2d}) "
          f"{'OK' if res == u+v else 'FAIL'}  [{time.perf_counter()-t0:.1f}s]")
print(f"Total bootstraps executed in this demo: {fhe.bootstrap_count}")