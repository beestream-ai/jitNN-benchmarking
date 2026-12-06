# NVIDIA A100, CUDA, 2026-12-05

The GPU head-to-head of jitNN against PyTorch and ONNX Runtime, `scripts/gpu_final.sh` with
`FRAMEWORKS="pt ort" ROUNDS=3`, summarised by `scripts/gpu_summary.py` into `summary.txt`. Same
machine, frameworks and method as [cuda-2026-11-19](../cuda-2026-11-19); jitNN and TornadoVM are
newer.

| | |
|---|---|
| GPU | NVIDIA A100 80GB PCIe, driver 610.57, CUDA 13.4, max SM clock 1410 MHz |
| Host | AArch64 (Arm Neoverse-N1), 128 cores |
| jitNN | `main` of 2026-12-05 (`0f58414`) on TornadoVM 8.2.0 (CUDA), JDK 25.0.2 |
| PyTorch | 2.14.1 (CUDA 13.0), `torch.compile` in the fastest mode per row |
| ONNX Runtime | 1.30.0, CUDA provider, built from source for AArch64 |
| TensorRT | not run (no build for this host) |

- `final.txt`: every timed row of the three interleaved rounds (framework order rotated per round),
  with the peak GPU memory of each run (`[mem] <run> <peak MB> <idle MB>`).
- `summary.txt`: per row and precision, the median over the rounds of each framework's host-to-host
  time, first-call time and peak memory, and jitNN's speedup over the faster of PyTorch and ONNX Runtime
  (above 1 means jitNN is faster).
- `logs/`: jitNN's training results per round and configuration.

As before, ONNX Runtime runs BERT without CUDA graphs (`opt-exh`; this build fails with CUDA error
700 in their replay) and ResNet-50 with them (`exh-graph`).
