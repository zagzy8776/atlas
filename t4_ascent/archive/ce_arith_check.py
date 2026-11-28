"""Offline arithmetic validation of the ce_allpos_bwd reduction (no GPU needed).

Simulates the kernel's exact structure in float32:
  * 8000-wide row, 256 threads, per-thread strided partials,
  * shared-memory tree reduction (s = 128, 64, ... 1),
and then compares three lse variants against the CPU reference `mx + ln(sum)`:
  FIXED  : mx + logf(sum)
  BUGGY  : mx + logf(sum) / 1.4426950   (= mx + ln(2)*ln(sum))
This proves the fixed kernel matches the reference to float32 noise while the old
one was off by ~2.7 nats, independent of any GPU run.
"""
import math
import struct


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


V = 8000
THREADS = 256
LOG2E = f32(1.4426950)


def tree_sum(partials):
    """Replicate: for (s = blockDim/2; s > 0; s >>= 1) if (t < s) red[t] += red[t+s]."""
    red = [f32(x) for x in partials]
    s = THREADS // 2
    while s > 0:
        for t in range(s):
            red[t] = f32(red[t] + red[t + s])
        s >>= 1
    return red[0]


def lse_of(row):
    mx = max(row)  # f32 comparisons; identical in CUDA fmaxf
    partials = [0.0] * THREADS
    for t in range(THREADS):
        acc = 0.0
        for j in range(t, V, THREADS):
            acc = f32(acc + f32(math.exp(f32(row[j] - mx))))  # exp2f((lg-mx)*log2e)
        partials[t] = acc
    return f32(mx + f32(math.log(tree_sum(partials))))


# Deterministic stand-in logits row with the init's scale (scale = sqrt(2/512)*0.02,
# W ~ U(-s,s) => sigma_logit ~ 0.016 * rms(final_norm)).
sigma = 0.0155
row = [f32(sigma * math.sin(i * 0.37) * math.cos(i * 0.0011) * 1.4) for i in range(V)]

mx = max(row)
ref_sum = 0.0
for x in row:
    ref_sum = f32(ref_sum + f32(math.exp(f32(x - mx))))
lse_ref = f32(mx + f32(math.log(ref_sum)))
lse_sim = lse_of(row)
lse_buggy = f32(mx + f32(f32(math.log(ref_sum)) / LOG2E))

print(f"row: V={V} sigma={sigma} max={mx:.6f} ln(sum)={math.log(ref_sum):.6f}")
print(f"  reference lse (sequential)      = {lse_ref:.6f}")
print(f"  FIXED  kernel lse (tree)        = {lse_sim:.6f}   diff={abs(lse_sim - lse_ref):.3e}")
print(f"  BUGGY  kernel lse (logf/log2e)  = {lse_buggy:.6f}   diff={abs(lse_buggy - lse_ref):.3e}")
assert abs(lse_sim - lse_ref) < 1e-4, "fixed kernel lse must match the reference"
assert abs(lse_buggy - lse_ref) > 1.0, "old kernel lse must be far off"
print("PASS: fixed lse == reference within f32 noise; buggy lse off by "
      f"{abs(lse_buggy - lse_ref):.4f} nats (matches the observed 6.2423 vs 8.9872).")
