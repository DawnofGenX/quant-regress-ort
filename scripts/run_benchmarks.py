#!/usr/bin/env python3
"""Export real PyTorch models (classifier + 7-DoF visuomotor action policy) to
FP32, Dynamic INT8, and Static QDQ INT8 ONNX, benchmark them with the C++20
quant-regress-ort binary on BOTH CPUExecutionProvider and CUDAExecutionProvider,
and gate every pair using `quant-regress diff`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "quant-regress-ort"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "datasets"
RUNS_DIR = ROOT / "runs"
QUANT_REGRESS_PY = Path("/home/pi/quant-regress/.venv/bin/python")
ORT_LIB = ROOT / "third_party" / "onnxruntime" / "lib"
NVIDIA_LIBS = Path("/home/pi/quant-regress-bench/.venv/lib/python3.12/site-packages/nvidia")


def cuda_env() -> dict[str, str]:
    env = os.environ.copy()
    ld_parts = [str(ORT_LIB)]
    if NVIDIA_LIBS.exists():
        for lib_dir in sorted(NVIDIA_LIBS.glob("*/lib")):
            ld_parts.append(str(lib_dir))
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


class VisuomotorPolicy(nn.Module):
    """Lightweight CNN + proprioception MLP predicting 7-DoF delta actions:
    [dx, dy, dz, droll, dpitch, dyaw, gripper]."""

    def __init__(self) -> None:
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
        )
        self.proprio = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(320, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 7),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        v = self.vision(image)
        p = self.proprio(state)
        return self.head(torch.cat([v, p], dim=1))


class DictCalibReader(CalibrationDataReader):
    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._iter = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def export_classify_models(n_samples: int = 100) -> tuple[Path, Path, Path, Path]:
    out = MODELS_DIR / "classify"
    data_out = DATA_DIR / "classify"
    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Use pretrained-architecture ResNet-18 (no internet needed if weights=None; try DEFAULT fallback)
    try:
        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        print("Loaded pretrained ResNet-18 weights")
    except Exception:
        model = tv_models.resnet18(weights=None)
        print("Using deterministically initialized ResNet-18 (offline)")
    model.eval()

    fp32 = out / "resnet18_fp32.onnx"
    dyn_i8 = out / "resnet18_dynamic_int8.onnx"
    qdq_i8 = out / "resnet18_static_qdq_int8.onnx"

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        (dummy,),
        str(fp32),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    xs = rng.standard_normal((n_samples, 3, 224, 224)).astype(np.float32)
    calib = [{"input": xs[i : i + 1]} for i in range(min(32, n_samples))]

    quantize_dynamic(str(fp32), str(dyn_i8), weight_type=QuantType.QInt8)
    quantize_static(
        str(fp32),
        str(qdq_i8),
        DictCalibReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    manifest = data_out / "manifest.jsonl"
    with manifest.open("w") as f:
        with torch.no_grad():
            for i in range(n_samples):
                x = xs[i : i + 1]
                # Use FP32 model argmax as deterministic reference label if offline
                lbl = int(model(torch.from_numpy(x)).argmax(dim=1).item())
                bin_path = data_out / f"img_{i:04d}.bin"
                x.tofile(bin_path)
                row = {
                    "id": f"cls_{i:04d}",
                    "task": "resnet18_classify",
                    "label": lbl,
                    "inputs": [
                        {
                            "name": "input",
                            "dtype": "float32",
                            "shape": [1, 3, 224, 224],
                            "file": bin_path.name,
                        }
                    ],
                }
                f.write(json.dumps(row) + "\n")
    return fp32, dyn_i8, qdq_i8, manifest


def export_action_models(n_samples: int = 100) -> tuple[Path, Path, Path, Path]:
    out = MODELS_DIR / "action"
    data_out = DATA_DIR / "action"
    out.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(123)
    rng = np.random.default_rng(123)
    model = VisuomotorPolicy().eval()

    # Scale final head slightly so outputs span typical LIBERO [-1, 1] action magnitudes
    with torch.no_grad():
        model.head[-1].weight.mul_(2.5)
        model.head[-1].bias.zero_()

    fp32 = out / "policy_fp32.onnx"
    dyn_i8 = out / "policy_dynamic_int8.onnx"
    qdq_i8 = out / "policy_static_qdq_int8.onnx"

    d_img = torch.randn(1, 3, 128, 128)
    d_state = torch.randn(1, 8)
    torch.onnx.export(
        model,
        (d_img, d_state),
        str(fp32),
        input_names=["image", "state"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    imgs = rng.standard_normal((n_samples, 3, 128, 128)).astype(np.float32)
    states = rng.standard_normal((n_samples, 8)).astype(np.float32)
    calib = [{"image": imgs[i : i + 1], "state": states[i : i + 1]} for i in range(min(32, n_samples))]

    quantize_dynamic(str(fp32), str(dyn_i8), weight_type=QuantType.QInt8)
    quantize_static(
        str(fp32),
        str(qdq_i8),
        DictCalibReader(calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    manifest = data_out / "manifest.jsonl"
    with manifest.open("w") as f:
        for i in range(n_samples):
            img_p = data_out / f"img_{i:04d}.bin"
            st_p = data_out / f"state_{i:04d}.bin"
            imgs[i : i + 1].tofile(img_p)
            states[i : i + 1].tofile(st_p)
            row = {
                "id": f"act_{i:04d}",
                "task": "policy_7dof",
                "inputs": [
                    {"name": "image", "dtype": "float32", "shape": [1, 3, 128, 128], "file": img_p.name},
                    {"name": "state", "dtype": "float32", "shape": [1, 8], "file": st_p.name},
                ],
            }
            f.write(json.dumps(row) + "\n")
    return fp32, dyn_i8, qdq_i8, manifest


def run_compare_and_gate(
    name: str,
    base: Path,
    cand: Path,
    manifest: Path,
    mode: str,
    provider: str,
    action_eps: float = 0.02,
) -> dict:
    run_dir = RUNS_DIR / f"{name}_{provider}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN),
        "compare",
        "--baseline-model", str(base),
        "--candidate-model", str(cand),
        "--dataset", str(manifest),
        "--out-dir", str(run_dir),
        "--mode", mode,
        "--provider", provider,
        "--warmup", "5",
        "--threads", "4",
        "--action-eps", str(action_eps),
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=cuda_env(), check=True)

    report_path = run_dir / "quant_regress_report.json"
    lower = (
        "kl_divergence,js_divergence,logit_l2_error"
        if mode == "classify"
        else "action_l1_error,action_l2_error,action_linf_error,xyz_pos_mae,rot_mae,gripper_flip"
    )
    gate_cmd = [
        str(QUANT_REGRESS_PY),
        "-m", "quant_regress.cli",
        "diff",
        str(run_dir / "baseline.jsonl"),
        str(run_dir / "candidate.jsonl"),
        "--max-drop", "0.02",
        "--lower-is-better", lower,
        "--report", str(report_path),
    ]
    res = subprocess.run(gate_cmd, capture_output=True, text=True)
    if res.returncode not in (0, 1):
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"quant-regress diff failed with exit {res.returncode} for {name}_{provider}")

    summary = json.loads((run_dir / "compare_summary.json").read_text())
    summary["gate_exit_code"] = res.returncode
    summary["name"] = name
    summary["provider"] = provider
    return summary


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    c_fp32, c_dyn, c_qdq, c_man = export_classify_models(100)
    a_fp32, a_dyn, a_qdq, a_man = export_action_models(100)

    # Also test inspect command
    insp = subprocess.run(
        [str(BIN), "inspect", "--model", str(a_fp32), "--provider", "cpu"],
        env=cuda_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    (RUNS_DIR / "inspect_action_fp32.json").write_text(insp.stdout)

    results = []
    for provider in ("cpu", "cuda"):
        results.append(run_compare_and_gate("resnet18_dyn_int8", c_fp32, c_dyn, c_man, "classify", provider))
        results.append(run_compare_and_gate("resnet18_qdq_int8", c_fp32, c_qdq, c_man, "classify", provider))
        results.append(run_compare_and_gate("policy7dof_dyn_int8", a_fp32, a_dyn, a_man, "action", provider, action_eps=0.01))
        results.append(run_compare_and_gate("policy7dof_qdq_int8", a_fp32, a_qdq, a_man, "action", provider, action_eps=0.01))

    out_summary = RUNS_DIR / "benchmark_suite_summary.json"
    out_summary.write_text(json.dumps(results, indent=2))
    print(f"Saved full suite summary to {out_summary}")


if __name__ == "__main__":
    main()
