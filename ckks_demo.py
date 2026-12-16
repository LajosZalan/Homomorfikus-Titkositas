import time
import numpy as np
from algorithms.ckks import CKKS


def banner(s):
    print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72)


banner("Setup (client): n=512 -> 256 slots, scale 2^40, 4 levels")
t0 = time.perf_counter()
he = CKKS(n=512, scale_bits=40, q0_bits=60, levels=4)
he.keygen()
print(f"keygen {time.perf_counter()-t0:.2f}s | modulus chain: " +
      ", ".join(f"q{l}=2^{q.bit_length()-1}" for l, q in enumerate(he.q)))

rng = np.random.default_rng(42)
P = he.slots
# synthetic normalised features per patient: age, blood pressure, cholesterol, glucose
X = rng.normal(0, 1, (4, P))

banner("1) Approximate arithmetic: results are right up to a tiny error (not exact like BFV)")
a, b = rng.uniform(-2, 2, P), rng.uniform(-2, 2, P)
ca, cb = he.encrypt(a), he.encrypt(b)
for name, ct, ref in (("Enc(a)            ", ca, a),
                      ("Enc(a) + Enc(b)   ", he.add(ca, cb), a + b),
                      ("Enc(a) * 0.37     ", he.mul_plain(ca, 0.37), a * 0.37),
                      ("Enc(a) * Enc(b)   ", he.mul(ca, cb), a * b),
                      ("rotate(Enc(a), 5) ", he.rotate(ca, 5), np.roll(a, -5))):
    err = np.max(np.abs(he.decrypt(ct).real - ref))
    print(f"{name} level {ct.level} | max abs error {err:.1e} (~2^{np.log2(err):.0f})")
print("-> one ciphertext holds 256 numbers: every operation is applied to all slots at once (SIMD).")

banner("2) Encrypted statistics: mean and variance of 256 blood-pressure values")
bp = rng.uniform(100, 180, P)
c = he.encrypt(bp / 100)
t0 = time.perf_counter()
c_mean = he.mul_plain(he.sum_slots(c), 1 / P)
c_sq = he.mul(c, c)
c_mean_sq = he.mul_plain(he.sum_slots(c_sq), 1 / P)
c_var = he.sub(c_mean_sq, he.mul(c_mean, c_mean))
print(f"server time {time.perf_counter()-t0:.2f}s | levels left: {c_var.level}")
m, v = he.decrypt(c_mean).real[0] * 100, he.decrypt(c_var).real[0] * 100 ** 2
print(f"mean     : {m:.6f}  | plaintext {bp.mean():.6f}")
print(f"variance : {v:.6f} | plaintext {bp.var():.6f}")

banner("3) Privacy-preserving ML: logistic-regression risk score for 256 patients at once")
w, bias = [0.8, 0.6, 0.5, 0.9], -0.3
cts = [he.encrypt(X[j]) for j in range(4)]
t0 = time.perf_counter()
z = he.mul_plain(cts[0], w[0])
for j in range(1, 4):
    z = he.add(z, he.mul_plain(cts[j], w[j]))
z = he.add_plain(z, bias)
z2 = he.mul(z, z)
z3 = he.mul(he.mul_plain(z, -0.004), z2)
sig = he.add_plain(he.add(he.mul_plain(z, 0.197), z3), 0.5)
print(f"server time {time.perf_counter()-t0:.2f}s | multiplicative levels used: {he.L - sig.level} of {he.L}")

score = he.decrypt(sig).real
zp = sum(wj * xj for wj, xj in zip(w, X)) + bias
poly = 0.5 + 0.197 * zp - 0.004 * zp ** 3
exact = 1 / (1 + np.exp(-zp))
print(f"HE result vs same polynomial in plaintext : max error {np.max(abs(score-poly)):.1e}   <- encryption error")
print(f"HE result vs true sigmoid                 : max error {np.max(abs(score-exact)):.1e}   <- polynomial approx. error")
print("first 5 patients  HE:", np.round(score[:5], 4), "\n                true:", np.round(exact[:5], 4))
print("Same high/low-risk decision (>0.5) for", int(np.sum((score > .5) == (exact > .5))), "of", P, "patients")

banner("4) Limited depth: repeated squaring until the modulus chain is used up")
c = he.encrypt(np.full(P, 1.0) + rng.uniform(-0.01, 0.01, P))
ref = he.decrypt(c).real
for d in range(1, he.L + 2):
    try:
        c = he.mul(c, c)
    except ValueError as e:
        print(f"squaring #{d}: STOP -> {e}")
        break
    ref = ref ** 2
    print(f"squaring #{d}: level {c.level} left | max error {np.max(np.abs(he.decrypt(c).real - ref)):.1e}")
