import time
import algorithms.paillier as paillier
from algorithms.bfv import BFV

data = [118, 135, 142, 127, 150, 121, 138, 133]
N = len(data)

def banner(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)

banner("1) Paillier (partially homomorphic): sum and weighted sum in the cloud")
pub, priv = paillier.keygen(bits=1024)                 # CLIENT
enc = [pub.encrypt(x) for x in data]                   # CLIENT -> cloud
print("Ciphertext example (first 60 digits):", str(enc[0])[:60], "...")

t0 = time.perf_counter()                               # SERVER (public key only)
c_sum = enc[0]
for c in enc[1:]:
    c_sum = pub.add(c_sum, c)
weights = [1, 2, 1, 2, 1, 2, 1, 2]
c_wsum = pub.mul_plain(enc[0], weights[0])
for c, w in zip(enc[1:], weights[1:]):
    c_wsum = pub.add(c_wsum, pub.mul_plain(c, w))
print(f"Server time: {time.perf_counter()-t0:.4f}s")

print("Sum          :", priv.decrypt(c_sum), "| plaintext check:", sum(data))
print("Weighted sum :", priv.decrypt(c_wsum), "| plaintext check:", sum(w*x for w, x in zip(weights, data)))
print("Mean         :", priv.decrypt(c_sum) / N, "(division by N done by the client after decrypting)")

banner("2) BFV (Ring-LWE, somewhat)")
he = BFV(n=1024, q_bits=100, t=65537)
he.keygen()
t0 = time.perf_counter()
enc = [he.encrypt(x) for x in data]
print(f"Encryption of {N} values: {time.perf_counter()-t0:.2f}s | fresh noise budget: {he.noise_budget(enc[0])} bits")

t0 = time.perf_counter()
c_sum = enc[0]
for c in enc[1:]:
    c_sum = he.add(c_sum, c)
# N*sum(x^2) - (sum x)^2  = N^2 * variance   (avoids division, which HE can't do)
sq = [he.multiply(c, c) for c in enc]
c_sq_sum = sq[0]
for c in sq[1:]:
    c_sq_sum = he.add(c_sq_sum, c)
c_var_n2 = he.sub(he.mul_plain(c_sq_sum, N), he.multiply(c_sum, c_sum))
print(f"Server time: {time.perf_counter()-t0:.2f}s | noise budget left: {he.noise_budget(c_var_n2)} bits")

s = he.decrypt(c_sum)
v = he.decrypt(c_var_n2)
mean = sum(data) / N
pvar = sum((x - mean) ** 2 for x in data) / N
print("Sum                :", s, "| check:", sum(data))
print("N^2 * variance     :", v, "| check:", N * N * pvar)
print("Variance (client)  :", v / N**2, "| check:", pvar)

banner("3) Noise growth: why 'somewhat' homomorphic? (repeated squaring of Enc(2))")
c, val = he.encrypt(2), 2
print(f"depth 0: noise budget {he.noise_budget(c):3d} bits")
for d in range(1, 8):
    c, val = he.multiply(c, c), (val * val)
    b = he.noise_budget(c)
    ok = he.decrypt(c) == (((val % he.t) + he.t // 2) % he.t) - he.t // 2
    print(f"depth {d}: noise budget {b:3d} bits | decrypts correctly: {ok}")
    if b <= 0:
        print("  -> noise exceeded the limit; a real FHE scheme would now BOOTSTRAP or use a bigger q.")
        break
