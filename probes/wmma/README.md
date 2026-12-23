# gfx1103 WMMA probe (INT4 and INT8)

Proves that the Radeon 780M (gfx1103) executes `v_wmma_i32_16x16x16_iu4`
correctly and at twice the INT8 rate, without a ROCm install or sudo.

- `wmma.hip`: HIP kernels compiled device-only by the system clang
  (`clang -x hip --offload-arch=gfx1103 --offload-device-only
  --no-gpu-bundle-output -nogpulib -nogpuinc -O3 -o wmma.hsaco wmma.hip`).
  `llvm-objdump -d --mcpu=gfx1103 wmma.hsaco` shows the native
  `v_wmma_i32_16x16x16_iu4` / `_iu8` instructions; target
  `amdgcn-amd-amdhsa--gfx1103`, wavefront size 32.
- `hsa_wmma.cpp`: host program on the HSA runtime (ROCr 7.2.4) extracted
  from Arch packages into `../rocr-local/root` (hsa-rocr, rocm-core,
  rocprofiler-register, fmt, google-glog, gflags; checked against the pacman
  sync database SHA-256). Build:
  `R=$(realpath ../rocr-local/root); c++ -O2 -std=c++17 -I$R/opt/rocm/include hsa_wmma.cpp -o hsa_wmma -L$R/opt/rocm/lib -Wl,-rpath-link,$R/usr/lib -lhsa-runtime64 -Wl,--disable-new-dtags,-rpath,$R/opt/rocm/lib:$R/usr/lib`

## Building the repo's HIP targets against a locally extracted ROCm

The repo Makefile discovers the HIP toolchain through `hipconfig` and works
out of the box with a system ROCm install (distro prefix `/usr` or upstream
`/opt/rocm`):

    make hip            # HIP microbenchmarks (bench_gemm, test_fit, make_shi4, ...)
    make WITH_HSA=1     # engine with the experimental --a4-hsa path

If instead you extracted the Arch packages locally into `../rocr-local/root`
(as above), point the Makefile at the extract explicitly:

    R=$(realpath ../rocr-local/root)
    make hip \
      ROCM_PATH=$R/opt/rocm \
      HIP_RPATH="$R/opt/rocm/lib:$R/usr/lib" \
      LDFLAGS="-Wl,-rpath-link,$R/usr/lib -Wl,--disable-new-dtags"

(`make WITH_HSA=1` takes the same overrides.) What each piece does:

- `ROCM_PATH=$R/opt/rocm` — the extract's ROCm root; feeds
  `-I$(ROCM_PATH)/include` (`HIP_INC`) and
  `-L$(ROCM_PATH)/lib64 -L$(ROCM_PATH)/lib -lhsa-runtime64` (`HIP_LIBS`).
- `HIP_RPATH=...` — bakes `-Wl,-rpath,...` into the binaries so the loader
  finds `libhsa-runtime64.so` at runtime. Off by default: distro ROCm in
  `/usr` is already on the loader's default search path.
- `-Wl,-rpath-link,$R/usr/lib` (passed via `LDFLAGS`, which `HIP_LINK_FLAGS`
  folds in) — the Arch extract splits ROCm (`$R/opt/rocm/lib`) from the HSA
  runtime's own dependencies (fmt, google-glog, gflags in `$R/usr/lib`);
  this lets the linker resolve them at link time.
- `-Wl,--disable-new-dtags` — emits the legacy `DT_RPATH` instead of the
  default `DT_RUNPATH`. `DT_RUNPATH` only covers a binary's *direct*
  dependencies, so `libhsa-runtime64`'s dependencies in `$R/usr/lib` would
  not be found; `DT_RPATH` is searched across the whole dependency tree.
  Alternatively, keep the default `DT_RUNPATH` and run the binaries with
  `LD_LIBRARY_PATH="$R/opt/rocm/lib:$R/usr/lib"`.

The standalone probe keeps its own manual build (the two commands above); if
plain `clang` is not on your PATH, use `$(hipconfig -l)/clang` — the same
compiler the Makefile derives as `HIPCXX`.

Result (2026-12-01): 16x16x16 products bit-exact against a CPU reference for
signed INT4 and INT8 (3 random matrices each, including the -8 / -128
extremes). Register-resident throughput on 12 CUs at up to 2.6 GHz:
INT8 15.4 TOPS, INT4 30.8 TOPS (2.0x). Vulkan/RADV (Mesa 26.2.5) exposes
only FP16 and INT8 cooperative matrices, so INT4 WMMA is reachable from HIP/HSA
code objects, not from SPIR-V.
