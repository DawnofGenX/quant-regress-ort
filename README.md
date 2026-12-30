# quant-regress-ort

Standalone C++20 **ONNX Runtime (`v1.32.0`)** inference and paired-precision regression backend that emits strict `quant-regress` v2 Generic JSONL artifacts (`baseline.jsonl`, `candidate.jsonl`) plus structured run summaries (`compare_summary.json`).

Keeping this native engine outside [`quant-regress`](https://github.com/DawnofGenX/quant-regress) preserves `quant-regress`'s zero-GPU, `numpy>=1.24`-only core.

## Features

- **Pure C++20 core (`qort_core`)** — zero OpenSSL or JSON library dependencies (built-in FIPS 180-4 SHA-256, JSON parser/escaper, raw `.bin` / NumPy `.npy` tensor loader).
- **Explicit execution providers (`cpu` / `cuda`)** — configures `OrtCUDAProviderOptionsV2` directly and **fails fast** if CUDA EP cannot initialize (no silent CPU fallback).
- **Two paired comparison modes:**
  - `classify`: `accuracy`, `top1_agreement`, `kl_divergence` ($D_{\text{KL}}(P_{\text{base}} \parallel P_{\text{cand}})$), `js_divergence`, `logit_l2_error`, `logit_cosine_sim`.
  - `action` (7-DoF continuous robotics policies): `action_within_eps`, `action_l1_error`, `action_l2_error`, `action_linf_error`, `xyz_pos_mae`, `rot_mae`, `gripper_flip`, `action_cosine_sim`.
- **Integrity hashing** — emits deterministic SHA-256 `doc_hash` and `target_hash` per item plus model file SHA-256 and peak RSS (`VmHWM`).

## Build & Test

```bash
# 1. Fetch official Microsoft ONNX Runtime v1.32.0 C++ SDK (CUDA 12 default; pass --cpu for CPU-only)
./scripts/fetch_ort.sh

# 2. Configure & build (use scripts/zig-cxx if system g++ is unavailable)
cmake -S . -B build -G Ninja \
  -DCMAKE_CXX_COMPILER="$PWD/scripts/zig-cxx" \
  -DORT_ROOT="$PWD/third_party/onnxruntime" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build

# 3. Run CTest unit tests
ctest --test-dir build --output-on-failure
```

## Usage

```bash
# Inspect an ONNX model
./build/quant-regress-ort inspect --model models/action/policy_fp32.onnx

# Compare FP32 vs quantized ONNX on CUDA (fails fast if CUDA EP unavailable)
./build/quant-regress-ort compare \
  --baseline-model models/action/policy_fp32.onnx \
  --candidate-model models/action/policy_static_qdq_int8.onnx \
  --dataset datasets/action/manifest.jsonl \
  --out-dir runs/policy7dof_qdq_int8_cuda \
  --mode action \
  --provider cuda \
  --warmup 5 \
  --action-eps 0.01

# Gate with quant-regress v2
/home/pi/quant-regress/.venv/bin/python -m quant_regress.cli diff \
  runs/policy7dof_qdq_int8_cuda/baseline.jsonl \
  runs/policy7dof_qdq_int8_cuda/candidate.jsonl \
  --max-drop 0.02 \
  --lower-is-better action_l1_error,action_l2_error,action_linf_error,xyz_pos_mae,rot_mae,gripper_flip
```

## Measured Benchmarks (RTX 5090 Laptop 24 GB + ORT v1.32.0, n=100 paired items)

Run via `scripts/run_benchmarks.py` (ResNet-18 uses pretrained ImageNet weights; 7-DoF policy is a CNN + proprioception MLP predicting `[dx, dy, dz, droll, dpitch, dyaw, gripper]`). Every pair was gated by `quant-regress diff --max-drop 0.02` with zero schema/hash errors (exit `0` or `1` only).

| Model / Precision | EP | FP32 → INT8 Size | FP32 Mean (p50) | INT8 Mean (p50) | Key Precision Metrics | Gate |
|---|---|---:|---:|---:|---|---:|
| `resnet18_dyn_int8` | CPU | 46.75 → 11.74 MB | 8.169 (8.045) ms | 6.965 (6.734) ms | top-1 96%, KL 0.0298, JS 0.0074 | FAIL (1) |
| `resnet18_qdq_int8` | CPU | 46.75 → 11.75 MB | 8.684 (8.683) ms | **3.252 (3.185) ms (2.67×)** | top-1 99%, KL 0.0283, JS 0.0070 | FAIL (1) |
| `resnet18_dyn_int8` | CUDA | 46.75 → 11.74 MB | 2.961 (1.539) ms | 14.348 (13.970) ms* | top-1 96%, KL 0.0298, JS 0.0074 | FAIL (1) |
| `resnet18_qdq_int8` | CUDA | 46.75 → 11.75 MB | **1.399 (1.402) ms** | 1.854 (1.773) ms* | top-1 98%, KL 0.0283, JS 0.0070 | FAIL (1) |
| `policy7dof_dyn_int8` | CPU | 2.96 → 0.76 MB | 0.241 (0.236) ms | 0.494 (0.466) ms | L1 0.00021, L-inf 0.00047, 0% grip flip | PASS (0) |
| `policy7dof_qdq_int8` | CPU | 2.96 → 0.76 MB | 0.249 (0.234) ms | **0.235 (0.227) ms** | L1 0.00046, L-inf 0.00094, 0% grip flip | FAIL (1) |
| `policy7dof_dyn_int8` | CUDA | 2.96 → 0.76 MB | 0.391 (0.374) ms | 1.402 (1.347) ms* | L1 0.00021, L-inf 0.00047, 0% grip flip | PASS (0) |
| `policy7dof_qdq_int8` | CUDA | 2.96 → 0.76 MB | 0.364 (0.361) ms | 0.516 (0.497) ms* | L1 0.00046, L-inf 0.00096, 0% grip flip | FAIL (1) |

\* ONNX Runtime logs `Memcpy nodes are added to the graph` on CUDA EP for dynamic/QDQ INT8 graphs where unsupported integer ops fall back to CPU — illustrating why measuring actual EP latency (not just theoretical compression) matters.

## Note on CUDA 12 Shared Libraries

When invoking `--provider cuda` on hosts without system-wide CUDA 12 libs, prepend `third_party/onnxruntime/lib` and your Python env's `nvidia/*/lib` directories (`libcudart.so.12`, `libcudnn*.so.9`, `libcublas*.so.12`) to `LD_LIBRARY_PATH`.

## Precision & Reliability Eval Suite

All JSONL artifacts emitted by `quant-regress-ort` (`action_l1_error`, `action_l2_error`, `action_linf_error`, `xyz_pos_mae`, `rot_mae`, `gripper_flip`, `kl_divergence`, `js_divergence`, `logit_l2_error`) are natively recognized as lower-is-better in [`quant-regress`](https://github.com/DawnofGenX/quant-regress) `v2.1.0+` without manual `--lower-is-better` flags.

| Repository | Layer | Headline Result |
|---|---|---|
| **[`quant-regress`](https://github.com/DawnofGenX/quant-regress)** (`PyPI 2.1.0`) | Zero-GPU paired CI gate + BFCL v3/v4 adapter | `Qwen3-4B` Weight×KV: `15/0` one-way abstention collapse on `irrelevance` |
| **[`mcp-chaos`](https://github.com/DawnofGenX/mcp-chaos)** (`PyPI 0.1.0`) | Wire-level JSON-RPC fault-injection proxy + Inspect AI plugin | `Qwen3-4B` Colab T4: `95% → 65%` pass (`p=0.03125`), unauthorized `$5,000` transfer |
| **[`quant-regress-ort`](https://github.com/DawnofGenX/quant-regress-ort)** (C++20) | ONNX Runtime `v1.32.0` CPU/CUDA precision backend | `2.67×` CPU QDQ INT8 ResNet-18 speedup vs. CUDA `Memcpy` fallback |
| **[`libero-vla-quant-suite`](https://github.com/DawnofGenX/libero-vla-quant-suite)** (Docker/OSMesa) | Observation-aligned LIBERO quantized-VLA precision suite | `SmolVLA` RTX 5090 Laptop 24 GB: `BF16` `100%` → `INT8` `48%` → `NF4` `2%` |
