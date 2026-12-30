# AGENTS.md

## Overview
`quant-regress-ort` is a standalone C++20 ONNX Runtime inference & paired-precision regression backend that emits `quant-regress` v2 Generic JSONL artifacts (`baseline.jsonl`, `candidate.jsonl`) plus structured run summaries (`compare_summary.json`). Keeping this native engine outside `/home/pi/quant-regress` preserves `quant-regress`'s minimal `numpy>=1.24`-only core.

## Architecture / Module Map
- `include/qort/sha256.hpp`, `src/sha256.cpp` — Pure C++20 FIPS 180-4 SHA-256 (zero OpenSSL dependency) for deterministic `doc_hash`, `target_hash`, and `model_sha256`.
- `include/qort/metrics.hpp`, `src/metrics.cpp` — Log-sum-exp softmax, forward KL divergence, Jensen-Shannon divergence, argmax, top-1 margin, L1 MAE, L2 RMSE, L-inf max abs error, cosine similarity, `action_within_eps`, `gripper_sign_flip`, and latency percentiles.
- `include/qort/json.hpp`, `src/json.cpp` — Minimal dependency-free JSON parser (for `manifest.jsonl`) and strict escaping serializer (for Generic JSONL and summary JSON).
- `include/qort/dataset.hpp`, `src/dataset.cpp` — Reads JSONL manifests referencing raw little-endian `.bin` or NumPy `.npy` tensors (`float32`, `int64`, `uint8`) and computes canonical per-item hashes.
- `include/qort/ort_session.hpp`, `src/ort_session.cpp` — RAII `OrtSessionRunner` wrapping `Ort::Env`/`Ort::Session` with explicit `cpu` and fail-fast `cuda` (`OrtCUDAProviderOptionsV2`), graph optimization levels, warmup iterations, `steady_clock` latency timing, `/proc/self/status` peak RSS (`VmHWM`), and model inspection.
- `include/qort/jsonl_writer.hpp`, `src/jsonl_writer.cpp` — Writes strict `quant-regress` v2 Generic JSONL and `compare_summary.json` with finite-float checks.
- `src/cli_main.cpp` — CLI (`quant-regress-ort inspect` and `quant-regress-ort compare --mode classify|action`).
- `tests/test_core.cpp` — Unit tests registered in CTest (`sha256`, metrics, JSON parser/serializer, `.npy` reader).
- `scripts/fetch_ort.sh` — Downloads official Microsoft ONNX Runtime `v1.32.0` C++ SDK (`--cpu` or default `gpu_cuda12`).
- `scripts/zig-cxx` — Thin compiler wrapper invoking `python3 -m ziglang c++ -target x86_64-linux-gnu.2.35` when system `g++` is absent.
- `scripts/run_benchmarks.py` — Exports real PyTorch models (classifier + 7-DoF visuomotor action policy) to FP32, Dynamic INT8, and Static QDQ INT8 ONNX, runs C++ benchmarks on both CPU and RTX 5090 CUDA, and gates outputs via `quant-regress diff`.

## Commands
```bash
# Fetch SDK (default CUDA 12; pass --cpu for CPU-only CI)
./scripts/fetch_ort.sh

# Configure & build (with zig c++ wrapper or system g++)
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER="$PWD/scripts/zig-cxx" -DORT_ROOT="$PWD/third_party/onnxruntime" -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run C++ unit tests
ctest --test-dir build --output-on-failure

# Inspect a model
./build/quant-regress-ort inspect --model path/to/model.onnx

# Compare FP32 vs quantized ONNX (emits quant-regress v2 Generic JSONL)
./build/quant-regress-ort compare \
  --baseline-model fp32.onnx \
  --candidate-model int8.onnx \
  --dataset dataset/manifest.jsonl \
  --out-dir runs/exp1 \
  --mode action \
  --provider cuda
```

## Conventions & Pitfalls
- **No silent CUDA fallback:** `--provider cuda` fails immediately if `CUDAExecutionProvider` cannot be initialized via `OrtCUDAProviderOptionsV2`.
- **Finite floats only:** `jsonl_writer` rejects `NaN`/`Inf` before emitting records so `quant-regress` never receives invalid JSON.
- **CUDA 12 shared libs on host:** When running `--provider cuda`, prepend `third_party/onnxruntime/lib` and the venv's `nvidia/*/lib` directories (providing `libcudart.so.12`, `libcudnn*.so.9`, `libcublas*.so.12`) to `LD_LIBRARY_PATH`.
- **Do not commit large artifacts:** `.onnx`, `.bin`, `.npy`, `third_party/onnxruntime/`, `build/`, and `runs/` are gitignored.
