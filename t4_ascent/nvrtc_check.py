"""Offline NVRTC gate: extract the KERNELS source from src/main.rs and compile it
with the locally installed CUDA 12.1 NVRTC for compute_75 (T4 = sm_75). This
catches kernel syntax/arity mistakes WITHOUT a GPU and without burning a Kaggle
run. Run before every `kaggle kernels push`.

Also numerically demonstrates the CE lse fix in float32 so the recorded numbers
(6.242290 vs 8.986644) are reproducible from first principles.
"""
import ctypes
import math
import os
import re
import struct
import sys

BASE = r"e:\realssabot-main (1)\realssabot-main"
SRC = os.path.join(BASE, "t4_ascent", "src", "main.rs")
BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"

src = open(SRC, encoding="utf-8").read()


def raw_const(name):
    """Extract one `const NAME: &str = r#"..."#;` raw string."""
    m = re.search(r'const ' + name + r': &str = r#"(.*?)"#;', src, re.S)
    if not m:
        sys.exit(f"FAIL: {name} raw string not found in main.rs")
    return m.group(1)


# Mirrors compile_kernels(): `let src = format!("{KERNELS}\n{KERNELS2}");`
kernels = raw_const("KERNELS") + "\n" + raw_const("KERNELS2")
print(f"KERNELS source: {len(kernels)} bytes (KERNELS + KERNELS2, as compile_kernels builds it)")

# --- print the audited CE lines so the fix is visible in the log -------------
for ln in kernels.splitlines():
    if "float lse" in ln or "int tgt = targets" in ln:
        print("  CE:", ln.strip())

# --- NVRTC compile ----------------------------------------------------------
os.add_dll_directory(BIN)
nvrtc = ctypes.CDLL(os.path.join(BIN, "nvrtc64_120_0.dll"))


class _Prog(ctypes.Structure):
    pass


ProgPtr = ctypes.POINTER(_Prog)
nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
nvrtc.nvrtcCreateProgram.argtypes = [
    ctypes.POINTER(ProgPtr), ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
]
nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
nvrtc.nvrtcCompileProgram.argtypes = [ProgPtr, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
nvrtc.nvrtcGetPTXSize.argtypes = [ProgPtr, ctypes.POINTER(ctypes.c_size_t)]
nvrtc.nvrtcGetPTX.restype = ctypes.c_int
nvrtc.nvrtcGetPTX.argtypes = [ProgPtr, ctypes.c_char_p]
nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
nvrtc.nvrtcGetProgramLogSize.argtypes = [ProgPtr, ctypes.POINTER(ctypes.c_size_t)]
nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
nvrtc.nvrtcGetProgramLog.argtypes = [ProgPtr, ctypes.c_char_p]

prog = ProgPtr()
rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), kernels.encode(), b"atlas_t4.cu", 0, None, None)
assert rc == 0, f"nvrtcCreateProgram rc={rc}"

opts = [b"--gpu-architecture=compute_75", b"-default-device", b"-lineinfo"]
arr = (ctypes.c_char_p * len(opts))(*opts)
rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)

n = ctypes.c_size_t()
nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
log = ctypes.create_string_buffer(n.value)
nvrtc.nvrtcGetProgramLog(prog, log)
print("--- NVRTC log ---")
print(log.value.decode(errors="replace").strip() or "(clean)")
if rc != 0:
    sys.exit(f"FAIL: NVRTC compile rc={rc}")

sz = ctypes.c_size_t()
assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
ptx = ctypes.create_string_buffer(sz.value)
assert nvrtc.nvrtcGetPTX(prog, ptx) == 0
ptx_s = ptx.value.decode(errors="replace")
names = sorted(set(re.findall(r"\.visible \.entry (\w+)", ptx_s)))
print(f"NVRTC OK: PTX {sz.value} bytes, compute_75, {len(names)} kernels: {', '.join(names)}")

# --- float32 arithmetic reconstruction of the two lse variants --------------
def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


ln2 = f32(math.log(2.0))
v = 8000
sigma = 0.0138  # impl(scale = sqrt(2/D)*0.02) => logits ~ N(0, sigma^2), tiny
row = [f32(sigma * math.cos(i * 0.7)) for i in range(v)]  # deterministic stand-in row
mx = max(row)
sum_ = f32(sum(f32(math.exp(f32(x - mx))) for x in row))
lse_fixed = f32(mx + f32(math.log(sum_)))
lse_buggy = f32(mx + f32(f32(math.log(sum_)) / f32(1.4426950)))
print(f"\nrow: ln(sum)={math.log(sum_):.6f}  lse_fixed={lse_fixed:.6f}  lse_buggy={lse_buggy:.6f}")
print(f"  fixed  == mx + ln(sum)          : {abs(lse_fixed - (mx + math.log(sum_))) < 1e-6}")
print(f"  buggy  == mx + ln(2)*ln(sum)    : {abs(lse_buggy - (mx + ln2 * math.log(sum_))) < 1e-6}")
print(f"  buggy/fixed ratio -> ln(2)      : {lse_buggy / lse_fixed:.6f}  (ln2={ln2:.6f})")
print("EXPECT on T4 (identity/next-token mismatch <1e-3): gpu_loss ~ 8.9872, not 6.2423")
