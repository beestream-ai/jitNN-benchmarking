# Performance

The [headline comparison](#against-pytorch-and-onnx-runtime) comes first: jitNN against PyTorch with
`torch.compile` and ONNX Runtime, on an A100, inference and training. [Earlier inference
runs](#earlier-inference-runs) follow, kept for reference and not comparable with it. The sections
after them track jitNN's own kernels, training steps, fusion, autotuning, several GPUs and compile
time; [Known gaps](#known-gaps) closes.

## Summary

Speedups are the faster baseline's time over jitNN's: above 1 means jitNN is faster.

From the A100 run of 2026-12-17 (TornadoVM 8.3.0, jitNN `develop`), every framework in its
fastest variant:

- **Inference.** jitNN is the fastest on six rows: ResNet-50 b1 FP32 (1.41x the best), ResNet-50
  b128 TF32 (1.00x), BERT-base 8 x 512 TF32 (1.03x) and all three BERT-base FP16 rows (1.01-1.16x).
  On the other 12 rows it runs at 0.64-0.97x the faster of PyTorch and ONNX Runtime: 0.75-0.97x on
  all but ResNet-50 b1 under TF32 (0.64x).
- **Training.** In FP32 jitNN runs at 0.94-1.11x PyTorch's speed; under TF32, 0.72-0.82x.
- **Own kernels only.** With no vendor library (`-Djitnn.native=off`, only the GPU driver), jitNN
  runs FP32 inference at 0.71-1.39x the faster of PyTorch and ONNX Runtime, the same as with the
  libraries on ResNet-50; FP16 inference at 0.18-0.44x; FP32 training at 0.71-1.10x PyTorch's speed.
- **First call and memory.** As in the 2026-11-19 run below; `torch.compile` in `max-autotune` took
  up to 1,096 s.

From the A100 run of 2026-12-11 (TornadoVM 8.3.0), every framework in its fastest variant:

- **Inference.** jitNN is the fastest on five rows: ResNet-50 b1 FP32 (1.41x the best), ResNet-50
  b128 TF32 (1.01x), BERT-base 8 x 512 TF32 (1.03x), BERT-base b1 FP16 (1.22x) and BERT-base
  8 x 512 FP16 (1.01x), and level on BERT-base 32 x 128 FP16 (0.98x). On the other 12 rows it runs
  at 0.65-0.97x the faster of PyTorch and ONNX Runtime: 0.76-0.97x on all but ResNet-50 b1 under
  TF32 (0.65x).
- **Training.** In FP32 jitNN runs at 0.94-1.11x PyTorch's speed; under TF32, 0.71-0.81x.
- **First call and memory.** As in the 2026-11-19 run below.

From the 2026-12-05 run (TornadoVM 8.2.0):

- **Inference.** jitNN is the fastest on four rows: ResNet-50 b1 FP32 (1.22x the best), ResNet-50
  b128 TF32 (1.01x), BERT-base 8 x 512 TF32 (1.02x) and BERT-base b1 FP16 (1.08x), and level on
  the other two BERT-base FP16 rows (0.98x). On the other 12 rows it runs at 0.58-0.96x the
  faster of PyTorch and ONNX Runtime: 0.74-0.96x on all but ResNet-50 b1 under TF32 (0.58x).
- **Training.** In FP32 jitNN runs at 0.93-1.04x PyTorch's speed; under TF32, 0.66-0.78x.
- **First call and memory.** As in the 2026-11-19 run below, except BERT-base TF32, which now holds
  up to 1.4 GB.

From the 2026-11-19 run (TornadoVM 8.1.0):

- **Inference.** jitNN is the fastest on ResNet-50 b1 FP32 (1.22x the best) and level on BERT-base
  FP16 (0.98-1.02x). On the other 14 rows it runs at 0.55-0.95x the faster of PyTorch and
  ONNX Runtime: 0.67-0.95x on all but ResNet-50 b1 under TF32 (0.55x).
- **Training.** In FP32 jitNN runs at 0.92-0.98x PyTorch's speed; under TF32, 0.65-0.76x.
- **First call.** From a cold start jitNN's first result takes 1.5-10 s. `torch.compile` takes
  8.8-14.5 s in `reduce-overhead` mode and 22-1,070 s in `max-autotune` (the 1,070 s rows are
  ResNet-50 FP32 at batch 32 and 128). In later runs, once their caches are filled, PyTorch takes
  3.5-10 s and jitNN 0.1-6.1 s. ONNX Runtime takes 0.4-11 s.
- **Memory.** At batch 1 the three frameworks hold 0.7-1.8 GB, except PyTorch on ResNet-50 in
  FP32 and TF32, which holds 9.9 GB against jitNN's 1.2-1.4 GB. At batch 128 on ResNet-50 in FP32
  and FP16, jitNN holds the most: 10.0 and 12.4 GB, against 8.0 and 4.7 GB for PyTorch and 7.1
  and 2.9 GB for ONNX Runtime.

TF32 is still the widest gap, and it matters most: TF32 is PyTorch's default for convolutions.

## Against PyTorch and ONNX Runtime

### Method

- **Models.** ResNet-50 and BERT-base (the encoder, 12 layers of 768), built by jitNN from the same
  seeds as the Python side, so every framework runs the same weights on the same inputs
  (`InferenceBenchAccelTest` and `scripts/inference.py`).
- **Timing.** Each timed call is host input in, forward pass, host output out: 10 warm-up calls,
  then the median of 50. Three rounds, interleaved, with the framework order rotated in each
  round; each table cell is the median of the three round medians (`scripts/gpu_final.sh` with
  `FRAMEWORKS="pt ort" ROUNDS=3`, summarised by `scripts/gpu_summary.py`).
- **Precision.** Three precisions, kept apart. FP32 is strict: TF32 off in every framework,
  cuDNN included. TF32 lets every framework use TF32 tensor cores for FP32 products and
  convolutions. FP16 runs the whole model in half precision (`Autocast.enableHalf` in jitNN).
  jitNN's FP32 outputs match PyTorch's to 3e-7 to 1e-6, its FP16 outputs to about 4e-4.
- **Variants.** Every framework runs in its fastest variant per row:
  - jitNN: the faster of its own kernels and `-Djitnn.native=auto` (FP32), with
    `-Djitnn.native.tf32=true` (TF32).
  - PyTorch: `torch.compile` with `reduce-overhead` or `max-autotune`, whichever was faster in a
    sweep on an A10.
  - ONNX Runtime: the CUDA provider, `exh-graph` on ResNet-50 (with CUDA graphs) and `opt-exh`
    on BERT. This build fails with CUDA error 700 in CUDA-graph replay on every BERT row, so BERT
    runs without CUDA graphs.
  - TensorRT was not run: there is no build for this host.
- **First call** is the time from loading the model to its first result in round 1, with every
  framework cache empty except TornadoVM's CUDA code cache, which keeps kernels compiled by earlier
  runs on the same TornadoVM build. Later rounds are quoted in the text.
- **Peak memory** is taken in round 1: the most device memory in use during the run, as
  `nvidia-smi` reports it every 100 ms, minus the memory in use before it. It includes each
  framework's CUDA context and allocator cache.

### NVIDIA A100 80GB PCIe, 2026-12-17

The same machine, frameworks, TornadoVM and method as the [2026-12-11 run](#nvidia-a100-80gb-pcie-2026-12-11)
below; jitNN is `develop` of that day (`abf3ce6`). The raw data is in
[results/a100/cuda-2026-12-17](results/a100/cuda-2026-12-17).

**Inference.** Milliseconds host to host; in brackets the first call (seconds), in braces the peak
GPU memory (MB). Fastest in bold. The last column is jitNN's speedup, the faster of PyTorch and
ONNX Runtime's time over jitNN's: above 1 means jitNN is faster.

| Workload | Precision | jitNN | PyTorch | ONNX Runtime | jitNN speedup vs best |
|---|---|---|---|---|---|
| ResNet-50 b1 | FP32 | **2.37** [5.0] {1243} | 4.39 [12.7] {9901} | 3.35 [6.1] {815} | 1.41x |
| ResNet-50 b32 | FP32 | 23.72 [6.0] {3393} | 20.11 [1096.2] {6519} | **20.05** [6.2] {1671} | 0.85x |
| ResNet-50 b128 | FP32 | 82.49 [6.1] {10017} | **71.73** [1029.1] {8019} | 78.84 [6.3] {7063} | 0.87x |
| ResNet-50 b1 | TF32 | 1.85 [2.2] {1425} | 1.73 [14.5] {9861} | **1.19** [0.4] {815} | 0.64x |
| ResNet-50 b32 | TF32 | 9.95 [2.1] {3207} | **8.26** [14.2] {9247} | 9.58 [0.5] {1665} | 0.83x |
| ResNet-50 b128 | TF32 | **30.23** [2.3] {8991} | 30.31 [14.1] {11693} | 35.17 [0.5] {5017} | 1.00x |
| ResNet-50 b1 | FP16 | 1.17 [2.3] {1315} | 1.21 [14.6] {777} | **0.94** [6.4] {803} | 0.80x |
| ResNet-50 b32 | FP16 | 5.64 [2.6] {4167} | **4.23** [79.1] {4101} | 5.47 [6.4] {1297} | 0.75x |
| ResNet-50 b128 | FP16 | 17.30 [3.1] {12433} | **14.48** [80.3] {5217} | 20.08 [6.4] {2949} | 0.84x |
| BERT-base b1 x 128 | FP32 | 3.22 [1.5] {941} | **2.96** [9.2] {1067} | 3.43 [11.3] {1443} | 0.92x |
| BERT-base b32 x 128 | FP32 | 47.98 [1.6] {1069} | **46.47** [9.4] {1241} | 50.33 [11.2] {1951} | 0.97x |
| BERT-base b8 x 512 | FP32 | 53.65 [1.6] {1071} | **49.38** [9.3] {1165} | 56.36 [11.3] {1945} | 0.92x |
| BERT-base b1 x 128 | TF32 | 1.73 [2.2] {949} | **1.47** [9.3] {1027} | 2.53 [0.7] {1433} | 0.85x |
| BERT-base b32 x 128 | TF32 | 12.33 [2.3] {1405} | **11.06** [40.9] {1247} | 14.21 [0.7] {1947} | 0.90x |
| BERT-base b8 x 512 | TF32 | **14.36** [2.3] {1407} | 14.74 [9.4] {1133} | 16.67 [0.6] {1945} | 1.03x |
| BERT-base b1 x 128 | FP16 | **1.02** [1.9] {1507} | 1.18 [24.0] {1491} | 2.42 [9.8] {1753} | 1.16x |
| BERT-base b32 x 128 | FP16 | **5.71** [2.3] {1699} | 5.82 [25.3] {1511} | 8.71 [9.8] {2011} | 1.02x |
| BERT-base b8 x 512 | FP16 | **6.14** [2.2] {1703} | 6.21 [9.6] {1469} | 10.20 [9.7] {2011} | 1.01x |

**Training.** Milliseconds per step, against PyTorch eager or compiled as marked per row.

| Workload | Precision | jitNN | PyTorch | jitNN speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | **28.54** | 31.56 (eager) | 1.11x |
| ResNet-50, CIFAR-10, batch 32, SGD | TF32 | 15.64 | **11.30** (compiled) | 0.72x |
| BERT-base, batch 8 x 128, Adam | FP32 | 40.68 | **38.44** (compiled) | 0.94x |
| BERT-base, batch 8 x 128, Adam | TF32 | 14.77 | **12.08** (compiled) | 0.82x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 105.36 | **99.59** (compiled) | 0.95x |
| GPT-2 (124M), batch 8 x 256, Adam | TF32 | 34.98 | **27.04** (compiled) | 0.77x |

**Against 2026-12-11.** jitNN's times are within 1.3% on every row, inference and training, but
BERT-base b1 x 128 TF32 (1.67 to 1.73 ms, 0.89x to 0.85x). PyTorch moved more:
BERT-base b1 FP16 from 1.23 to 1.18 ms (jitNN's speedup 1.22x to 1.16x) and BERT-base 32 x 128
FP16 from 5.60 to 5.82 ms, where jitNN is now the fastest (1.02x).

**jitNN's own kernels only.** The same jitNN with `-Djitnn.native=off` and `LD_LIBRARY_PATH` empty:
no cuBLAS, cuDNN or other CUDA library is loaded, only the GPU driver, and every operator is a jitNN
kernel compiled by TornadoVM ([results/a100/cuda-2026-12-17-kernels](results/a100/cuda-2026-12-17-kernels)).
These kernels have no TF32 mode. Milliseconds host to host, median of three rounds; PyTorch and
ONNX Runtime from the run above.

| Workload | Precision | jitNN kernels | jitNN with libraries | PyTorch | ONNX Runtime | kernels speedup vs best |
|---|---|---|---|---|---|---|
| ResNet-50 b1 | FP32 | 2.41 | 2.37 | 4.39 | 3.35 | 1.39x |
| ResNet-50 b32 | FP32 | 23.70 | 23.72 | 20.11 | 20.05 | 0.85x |
| ResNet-50 b128 | FP32 | 82.38 | 82.49 | 71.73 | 78.84 | 0.87x |
| BERT-base b1 x 128 | FP32 | 4.19 | 3.22 | 2.96 | 3.43 | 0.71x |
| BERT-base b32 x 128 | FP32 | 57.41 | 47.98 | 46.47 | 50.33 | 0.81x |
| BERT-base b8 x 512 | FP32 | 63.07 | 53.65 | 49.38 | 56.36 | 0.78x |
| ResNet-50 b1 | FP16 | 2.33 | 1.17 | 1.21 | 0.94 | 0.40x |
| ResNet-50 b32 | FP16 | 22.23 | 5.64 | 4.23 | 5.47 | 0.19x |
| ResNet-50 b128 | FP16 | 80.19 | 17.30 | 14.48 | 20.08 | 0.18x |
| BERT-base b1 x 128 | FP16 | 2.69 | 1.02 | 1.18 | 2.42 | 0.44x |
| BERT-base b32 x 128 | FP16 | 16.29 | 5.71 | 5.82 | 8.71 | 0.36x |
| BERT-base b8 x 512 | FP16 | 18.48 | 6.14 | 6.21 | 10.20 | 0.34x |

| Workload | Precision | jitNN kernels | PyTorch | kernels speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | 28.61 | 31.56 | 1.10x |
| BERT-base, batch 8 x 128, Adam | FP32 | 53.80 | 38.44 | 0.71x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 135.40 | 99.59 | 0.74x |

On ResNet-50 FP32 the kernels alone are as fast as with the libraries. BERT-base FP32 loses
1.2-1.3x without cuBLAS and fused attention. FP16 is the gap: ResNet-50 in FP16 takes as long as in
FP32 on the kernels (its convolutions do not use tensor cores), and BERT-base FP16 runs 2.6-3.0x
slower than with cuBLASLt and CUTLASS.

### NVIDIA A100 80GB PCIe, 2026-12-11

The same machine, frameworks and method as the [2026-12-05 run](#nvidia-a100-80gb-pcie-2026-12-05)
below; jitNN is `main` of that day (`99b39c3`) on TornadoVM 8.3.0. The raw data is in
[results/a100/cuda-2026-12-11](results/a100/cuda-2026-12-11).

**Inference.** Milliseconds host to host; in brackets the first call (seconds), in braces the peak
GPU memory (MB). Fastest in bold. The last column is jitNN's speedup, the faster of PyTorch and
ONNX Runtime's time over jitNN's: above 1 means jitNN is faster.

| Workload | Precision | jitNN | PyTorch | ONNX Runtime | jitNN speedup vs best |
|---|---|---|---|---|---|
| ResNet-50 b1 | FP32 | **2.38** [4.9] {1242} | 4.41 [12.7] {9900} | 3.35 [6.1] {814} | 1.41x |
| ResNet-50 b32 | FP32 | 23.81 [5.8] {3392} | 20.46 [1017.1] {6520} | **20.14** [6.4] {1662} | 0.85x |
| ResNet-50 b128 | FP32 | 82.52 [6.2] {10016} | **72.22** [1033.6] {8018} | 79.05 [6.4] {7060} | 0.88x |
| ResNet-50 b1 | TF32 | 1.84 [2.2] {1432} | 1.76 [12.3] {9860} | **1.19** [0.4] {814} | 0.65x |
| ResNet-50 b32 | TF32 | 10.08 [2.0] {3206} | **8.27** [13.7] {9246} | 9.69 [0.4] {1668} | 0.82x |
| ResNet-50 b128 | TF32 | **30.25** [2.3] {8744} | 30.45 [14.1] {11692} | 35.99 [0.5] {5014} | 1.01x |
| ResNet-50 b1 | FP16 | 1.17 [2.3] {1314} | 1.25 [14.3] {776} | **0.93** [6.3] {864} | 0.80x |
| ResNet-50 b32 | FP16 | 5.70 [2.6] {4166} | **4.34** [79.1] {3988} | 5.55 [6.6] {1294} | 0.76x |
| ResNet-50 b128 | FP16 | 17.42 [3.1] {12432} | **14.91** [81.7] {5216} | 20.37 [6.6] {2948} | 0.86x |
| BERT-base b1 x 128 | FP32 | 3.25 [1.6] {940} | **2.98** [8.9] {1066} | 3.43 [11.8] {1442} | 0.92x |
| BERT-base b32 x 128 | FP32 | 48.09 [1.6] {1068} | **46.47** [9.5] {1240} | 50.30 [11.7] {1944} | 0.97x |
| BERT-base b8 x 512 | FP32 | 53.75 [1.7] {1070} | **49.36** [9.3] {1150} | 56.43 [11.8] {1946} | 0.92x |
| BERT-base b1 x 128 | TF32 | 1.67 [2.1] {948} | **1.48** [8.8] {1026} | 2.40 [0.7] {1432} | 0.89x |
| BERT-base b32 x 128 | TF32 | 12.28 [2.3] {1404} | **11.05** [41.4] {1246} | 14.19 [0.7] {1946} | 0.90x |
| BERT-base b8 x 512 | TF32 | **14.31** [2.2] {1406} | 14.77 [9.2] {1132} | 16.80 [0.7] {1946} | 1.03x |
| BERT-base b1 x 128 | FP16 | **1.01** [1.9] {1506} | 1.23 [23.2] {1488} | 2.30 [10.2] {1758} | 1.22x |
| BERT-base b32 x 128 | FP16 | 5.74 [2.3] {1698} | **5.60** [24.8] {1510} | 8.65 [9.9] {2008} | 0.98x |
| BERT-base b8 x 512 | FP16 | **6.16** [2.3] {1702} | 6.21 [9.8] {1468} | 10.08 [9.6] {2010} | 1.01x |

**Training.** Milliseconds per step, against PyTorch eager or compiled as marked per row.

| Workload | Precision | jitNN | PyTorch | jitNN speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | **28.65** | 31.85 (eager) | 1.11x |
| ResNet-50, CIFAR-10, batch 32, SGD | TF32 | 15.79 | **11.24** (compiled) | 0.71x |
| BERT-base, batch 8 x 128, Adam | FP32 | 40.67 | **38.25** (compiled) | 0.94x |
| BERT-base, batch 8 x 128, Adam | TF32 | 14.87 | **12.08** (compiled) | 0.81x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 105.13 | **99.26** (compiled) | 0.94x |
| GPT-2 (124M), batch 8 x 256, Adam | TF32 | 34.87 | **26.96** (compiled) | 0.77x |

**Against 2026-12-05.**

- **Batch 1** gained on every row: ResNet-50 FP32 2.74 to 2.38 ms (1.22x to 1.41x), TF32 2.05 to
  1.84 ms (0.58x to 0.65x); BERT-base FP32 3.58 to 3.25 ms (0.84x to 0.92x), TF32 1.84 to 1.67 ms
  (0.80x to 0.89x), FP16 1.14 to 1.01 ms (1.08x to 1.22x). Run on the same jitNN code, TornadoVM
  8.3.0 alone makes batch 1 1.07-1.16x faster than 8.2.0: less host time per call.
- **Larger batches** gained 1-3%; BERT-base 8 x 512 FP16 is now the fastest of the three (1.01x).
- **Training** steps are 1-10% shorter. ResNet-50 FP32 is now 1.11x PyTorch eager (28.65 against
  31.85 ms); TF32 rows run at 0.71-0.81x, from 0.66-0.78x.
- **Memory** is unchanged, except ResNet-50 b128 TF32 (8.7 GB, from 9.0 GB).

### NVIDIA A100 80GB PCIe, 2026-12-05

The same machine, frameworks and method as the [2026-11-19 run](#nvidia-a100-80gb-pcie-2026-11-19)
below; jitNN is `main` of that day (`0f58414`) on TornadoVM 8.2.0. The raw data is in
[results/a100/cuda-2026-12-05](results/a100/cuda-2026-12-05).

**Inference.** Milliseconds host to host; in brackets the first call (seconds), in braces the peak
GPU memory (MB). Fastest in bold. The last column is jitNN's speedup, the faster of PyTorch and
ONNX Runtime's time over jitNN's: above 1 means jitNN is faster.

| Workload | Precision | jitNN | PyTorch | ONNX Runtime | jitNN speedup vs best |
|---|---|---|---|---|---|
| ResNet-50 b1 | FP32 | **2.74** [6.4] {1242} | 4.45 [12.5] {9900} | 3.35 [6.4] {814} | 1.22x |
| ResNet-50 b32 | FP32 | 24.39 [10.0] {3392} | 20.18 [1007.3] {6518} | **20.13** [6.4] {1666} | 0.83x |
| ResNet-50 b128 | FP32 | 84.27 [9.6] {10016} | **72.02** [1050.1] {8018} | 79.03 [6.3] {7060} | 0.85x |
| ResNet-50 b1 | TF32 | 2.05 [2.1] {1432} | 1.79 [14.1] {9860} | **1.19** [0.4] {694} | 0.58x |
| ResNet-50 b32 | TF32 | 10.31 [2.7] {3206} | **8.37** [13.6] {9246} | 9.76 [0.4] {1664} | 0.81x |
| ResNet-50 b128 | TF32 | **30.39** [2.5] {9042} | 30.65 [14.1] {11692} | 35.72 [0.5] {5014} | 1.01x |
| ResNet-50 b1 | FP16 | 1.18 [4.4] {1314} | 1.22 [15.4] {776} | **0.94** [6.3] {802} | 0.80x |
| ResNet-50 b32 | FP16 | 5.86 [4.1] {4166} | **4.31** [74.6] {3908} | 5.53 [6.4] {1296} | 0.74x |
| ResNet-50 b128 | FP16 | 17.54 [4.8] {12432} | **14.47** [85.4] {5216} | 20.26 [6.6] {2950} | 0.82x |
| BERT-base b1 x 128 | FP32 | 3.58 [1.7] {940} | **3.00** [9.0] {1066} | 3.44 [11.5] {1432} | 0.84x |
| BERT-base b32 x 128 | FP32 | 48.45 [1.6] {1068} | **46.36** [9.4] {1240} | 50.10 [11.3] {2010} | 0.96x |
| BERT-base b8 x 512 | FP32 | 54.84 [1.9] {1070} | **49.35** [9.3] {1150} | 56.47 [11.3] {1944} | 0.90x |
| BERT-base b1 x 128 | TF32 | 1.84 [2.1] {948} | **1.48** [9.2] {1026} | 2.61 [0.7] {1432} | 0.80x |
| BERT-base b32 x 128 | TF32 | 12.56 [2.2] {1404} | **11.03** [39.1] {1246} | 14.27 [0.6] {1948} | 0.88x |
| BERT-base b8 x 512 | TF32 | **14.50** [2.2] {1406} | 14.74 [9.2] {1132} | 16.75 [0.7] {1944} | 1.02x |
| BERT-base b1 x 128 | FP16 | **1.14** [2.7] {1506} | 1.23 [24.2] {1490} | 2.31 [10.0] {1786} | 1.08x |
| BERT-base b32 x 128 | FP16 | 5.83 [2.6] {1698} | **5.71** [25.3] {1510} | 8.68 [9.7] {2008} | 0.98x |
| BERT-base b8 x 512 | FP16 | 6.24 [2.7] {1702} | **6.11** [9.4] {1468} | 10.15 [9.8] {2520} | 0.98x |

**Training.** Milliseconds per step, against PyTorch eager or compiled as marked per row.

| Workload | Precision | jitNN | PyTorch | jitNN speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | **31.98** | 33.13 (eager) | 1.04x |
| ResNet-50, CIFAR-10, batch 32, SGD | TF32 | 17.03 | **11.29** (compiled) | 0.66x |
| BERT-base, batch 8 x 128, Adam | FP32 | 41.35 | **38.30** (compiled) | 0.93x |
| BERT-base, batch 8 x 128, Adam | TF32 | 15.45 | **12.06** (compiled) | 0.78x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 106.29 | **99.32** (compiled) | 0.93x |
| GPT-2 (124M), batch 8 x 256, Adam | TF32 | 36.10 | **26.93** (compiled) | 0.75x |

**Against 2026-11-19.**

- **TF32** gained on every row. BERT-base: batch 1 from 0.67x to 0.80x, 32 x 128 from 0.76x to
  0.88x, 8 x 512 from 0.72x to 1.02x (20.60 to 14.50 ms). ResNet-50: 0.55x to 0.58x, 0.76x to
  0.81x, 0.95x to 1.01x. Training: 0.66-0.78x, from 0.65-0.76x. The BERT gains come from cuBLASLt
  products with fused bias and GELU, and attention on the FP16 tensor-core kernel.
- **FP32 and FP16** stay within run-to-run noise. ResNet-50 FP32 training is now
  1.04x, mostly because PyTorch eager was slower this time (33.13 against 31.20 ms).
- **Memory.** BERT-base TF32 at batch 32 and 8 x 512 holds 1.4 GB, up from 1.0 GB, for the FP16
  copies the attention kernel reads.

### NVIDIA A100 80GB PCIe, 2026-11-19

The setup:

- **GPU:** driver 610.57, CUDA 13.4, max SM clock 1410 MHz.
- **Host:** AArch64 (Arm Neoverse-N1), 128 cores.
- **jitNN:** `main` of that day (`fadd058`, the library code of release 0.1.0-alpha) on
  TornadoVM 8.1.0, JDK 25.0.2.
- **PyTorch:** 2.14.1 (CUDA 13.0).
- **ONNX Runtime:** 1.30.0, built from source for AArch64.

The raw data is in [results/a100/cuda-2026-11-19](results/a100/cuda-2026-11-19).

**Inference.** Milliseconds host to host; in brackets the first call (seconds), in braces the peak
GPU memory (MB). Fastest in bold. The last column is jitNN's speedup, the faster of PyTorch and
ONNX Runtime's time over jitNN's: above 1 means jitNN is faster.

| Workload | Precision | jitNN | PyTorch | ONNX Runtime | jitNN speedup vs best |
|---|---|---|---|---|---|
| ResNet-50 b1 | FP32 | **2.75** [9.1] {1243} | 4.42 [12.1] {9901} | 3.34 [6.1] {815} | 1.21x |
| ResNet-50 b32 | FP32 | 24.34 [10.0] {3393} | 20.32 [1069.5] {6521} | **20.18** [6.1] {1663} | 0.83x |
| ResNet-50 b128 | FP32 | 84.17 [9.6] {10017} | **72.24** [1019.2] {8019} | 78.89 [6.3] {7063} | 0.86x |
| ResNet-50 b1 | TF32 | 2.17 [2.8] {1373} | 1.72 [14.3] {9861} | **1.19** [0.4] {687} | 0.55x |
| ResNet-50 b32 | TF32 | 10.89 [1.9] {3171} | **8.34** [14.0] {9247} | 9.72 [0.4] {1667} | 0.77x |
| ResNet-50 b128 | TF32 | 31.94 [2.5] {8709} | **30.41** [13.8] {11693} | 35.77 [0.5] {5015} | 0.95x |
| ResNet-50 b1 | FP16 | 1.20 [4.2] {1315} | 1.23 [14.5] {777} | **0.94** [6.4] {801} | 0.78x |
| ResNet-50 b32 | FP16 | 6.03 [4.1] {4167} | **4.41** [75.9] {3909} | 5.53 [6.4] {1295} | 0.73x |
| ResNet-50 b128 | FP16 | 17.44 [4.5] {12433} | **14.48** [83.7] {4725} | 20.62 [6.5] {2949} | 0.83x |
| BERT-base b1 x 128 | FP32 | 3.61 [1.8] {949} | **2.92** [8.8] {1067} | 3.41 [11.1] {1435} | 0.81x |
| BERT-base b32 x 128 | FP32 | 49.32 [1.9] {1077} | **46.28** [9.3] {1241} | 50.22 [11.3] {1949} | 0.94x |
| BERT-base b8 x 512 | FP32 | 55.72 [1.8] {1079} | **49.43** [9.2] {1151} | 56.41 [11.1] {1947} | 0.89x |
| BERT-base b1 x 128 | TF32 | 2.19 [1.5] {949} | **1.46** [8.9] {1027} | 2.45 [0.6] {1459} | 0.67x |
| BERT-base b32 x 128 | TF32 | 14.40 [1.5] {1045} | **11.01** [40.4] {1247} | 14.24 [0.6] {1951} | 0.76x |
| BERT-base b8 x 512 | TF32 | 20.60 [1.5] {1047} | **14.79** [9.7] {1133} | 16.66 [0.6] {1945} | 0.72x |
| BERT-base b1 x 128 | FP16 | **1.15** [2.7] {1507} | 1.17 [22.5] {1489} | 2.31 [9.8] {1787} | 1.02x |
| BERT-base b32 x 128 | FP16 | **5.82** [2.6] {1699} | 5.84 [30.1] {1511} | 8.65 [10.0] {2009} | 1.00x |
| BERT-base b8 x 512 | FP16 | 6.24 [2.7] {1703} | **6.12** [9.4] {1469} | 10.15 [9.9] {2011} | 0.98x |

**Training.** Milliseconds per step (forward, backward, optimiser step), against PyTorch eager or
compiled as marked per row (`ModelProfileAccelTest` and `scripts/gtrain.py`, same models and
seeds). ONNX Runtime does not train.

| Workload | Precision | jitNN | PyTorch | jitNN speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | 31.69 | **31.20** (eager) | 0.98x |
| ResNet-50, CIFAR-10, batch 32, SGD | TF32 | 17.36 | **11.28** (compiled) | 0.65x |
| BERT-base, batch 8 x 128, Adam | FP32 | 41.64 | **38.27** (compiled) | 0.92x |
| BERT-base, batch 8 x 128, Adam | TF32 | 15.87 | **12.07** (compiled) | 0.76x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 107.07 | **99.45** (compiled) | 0.93x |
| GPT-2 (124M), batch 8 x 256, Adam | TF32 | 36.91 | **26.99** (compiled) | 0.73x |

### Reading

- **Strict FP32.** jitNN is closest here: 0.81-0.93x on inference and 0.92-0.98x on training,
  and ahead on ResNet-50 at batch 1 (1.22x).
- **FP16.** jitNN is level with PyTorch on BERT-base, and at 0.73-0.83x on ResNet-50, where its
  convolutions trail cuDNN's.
- **TF32.** The gap is largest here, 0.55-0.95x on inference and 0.65-0.76x on training. It is
  widest at batch 1 (0.55x on ResNet-50, 0.67x on BERT-base) and narrows to 0.95x on ResNet-50 at
  batch 128.
- **First call, cold.** jitNN compiles its plan in 1.5-10 s, the longest being ResNet-50 FP32
  on its own kernels. `torch.compile` takes 8.8-14.5 s in `reduce-overhead` mode and 22-1,070 s
  in `max-autotune` mode; ResNet-50 FP32 at batch 32 and 128 are the rows over 1,000 s.
- **First call, later rounds.** Both frameworks are faster once their caches are filled:
  PyTorch's from 3.5 to 10 s, jitNN's from 0.1 to 6.1 s. Which time applies to a deployment
  depends on whether its compile caches survive a restart.
- **Memory.** jitNN holds 0.9-1.7 GB on BERT-base, against 1.0-1.5 GB for PyTorch and 1.4-2.0 GB
  for ONNX Runtime. On ResNet-50 at large batch it holds the most: its compiled plan keeps every
  intermediate the plan needs on the device, even with buffer reuse.

## Earlier inference runs

These runs predate the method above. They are kept for reference and should not be quoted against
it, for three reasons:

- PyTorch ran eagerly, without `torch.compile` or CUDA graphs.
- Each was a single round, not interleaved.
- On NVIDIA GPUs, jitNN's vendor-library column sent FP32 convolutions to cuDNN, whose default math
  is TF32 on Ampere and newer GPUs, while PyTorch and ONNX Runtime ran with TF32 off. The
  ResNet-50 FP32 rows of that column are therefore TF32 against FP32, which is where its
  1.3-2.6x leads came from. At batch 32, its 11.3 ms then is close to the 10.9 ms of the TF32 row
  now, and its own-kernel 24.1 ms to the 24.3 ms of the strict FP32 row; under the strict method
  it runs at 0.83-0.85x at batch 32 and 128. jitNN has since sent FP32 convolutions to cuDNN only with
  `-Djitnn.native.tf32=true`.

The Apple M4 Pro run has no TF32 question (Apple GPUs have no TF32), but it has the first two
limits. None of the three has been re-run under the new method yet.

### NVIDIA A100 80GB PCIe (CUDA 13.4, 2026-10-23; superseded by the run above)

| Workload | jitNN kernels | autotuned | vendor libraries | PyTorch (eager) | ONNX Runtime 1.30 |
|---|---|---|---|---|---|
| ResNet-50 b1 FP32 | 3.46 | 3.56 | **3.40** | 8.12 | 4.05 |
| ResNet-50 b32 FP32 | 24.1 | 23.8 | **11.3** | 31.7 | 29.3 |
| ResNet-50 b128 FP32 | 86.9 | 87.0 | **37.8** | 87.1 | 78.7 |
| ResNet-50 b1 FP16 | 2.92 | 2.89 | **1.60** | 9.78 | 3.57 |
| ResNet-50 b32 FP16 | 24.3 | 23.9 | **7.81** | 14.6 | 8.16 |
| ResNet-50 b128 FP16 | 87.9 | 87.7 | 26.3 | 28.3 | **20.5** |
| BERT-base b1 x 128 FP32 | 4.95 | 4.89 | 3.90 | 5.56 | **3.59** |
| BERT-base b32 x 128 FP32 | 62.9 | 62.9 | 50.2 | **45.7** | 53.6 |
| BERT-base b8 x 512 FP32 | 69.2 | 69.1 | 55.4 | **49.2** | 60.4 |
| BERT-base b1 x 128 FP16 | 3.50 | 3.45 | **1.49** | 6.13 | 2.59 |
| BERT-base b32 x 128 FP16 | 20.1 | 18.8 | 7.27 | **6.24** | 10.4 |
| BERT-base b8 x 512 FP16 | 26.0 | 24.2 | 8.19 | **6.70** | 12.0 |

### NVIDIA RTX 5070 Ti (CUDA 13.0, 2026-10-23; earlier method)

| Workload | jitNN kernels | autotuned | vendor libraries | PyTorch (eager) | ONNX Runtime 1.31 |
|---|---|---|---|---|---|
| ResNet-50 b1 FP32 | 1.99 | 1.99 | **1.98** | 3.91 | 3.18 |
| ResNet-50 b32 FP32 | 24.2 | 24.2 | **14.8** | 22.3 | 18.7 |
| ResNet-50 b128 FP32 | 95.7 | 95.0 | **58.8** | 93.9 | 78.7 |
| ResNet-50 b1 FP16 | 1.94 | 1.91 | **0.88** | 1.72 | 0.90 |
| ResNet-50 b32 FP16 | 24.7 | 24.3 | 9.06 | 11.4 | **7.6** |
| ResNet-50 b128 FP16 | 97.8 | 95.3 | 35.3 | 50.5 | **34.2** |
| BERT-base b1 x 128 FP32 | 4.50 | 3.99 | 3.00 | 2.95 | **2.40** |
| BERT-base b32 x 128 FP32 | 76.1 | 49.0 | 41.4 | **36.8** | 39.5 |
| BERT-base b8 x 512 FP32 | 82.9 | 57.2 | 47.4 | **40.8** | 45.5 |
| BERT-base b1 x 128 FP16 | 2.16 | 2.13 | **0.95** | 1.35 | 1.28 |
| BERT-base b32 x 128 FP16 | 20.5 | 19.4 | 11.9 | **9.8** | 14.1 |
| BERT-base b8 x 512 FP16 | 27.2 | 27.8 | 12.6 | **10.5** | 17.0 |

On this GPU the vendor-library rows need a TornadoVM that loads the CUDA 13 libraries before older
ones (beehive-lab/TornadoVM#1280): cuBLAS 12.0 has no kernels for Blackwell GPUs and ran SGEMM at
9.7 TFLOP/s against 33.6 for cuBLAS 13.1, which made BERT slower with vendor libraries than without.

### Apple M4 Pro (Metal, 2026-10-18; earlier method)

PyTorch 2.14.1 on MPS; ONNX Runtime 1.31.0 with the CoreML provider on the CPU and GPU (not the
Neural Engine); jitNN with MLX 0.32.3 (`scripts/run_mac.sh`).

| Workload | jitNN kernels | jitNN with MLX | PyTorch MPS | ONNX Runtime CoreML |
|---|---|---|---|---|
| ResNet-50 b1 FP32 | 7.99 | 7.80 | 10.11 | **5.84** |
| ResNet-50 b32 FP32 | 115.4 | 82.7 | 99.3 | **60.9** |
| ResNet-50 b128 FP32 | 455.7 | 320.9 | 383.7 | **248.0** |
| ResNet-50 b1 FP16 | 7.76 | 7.51 | 9.34 | **3.00** |
| ResNet-50 b32 FP16 | 115.6 | 66.3 | 81.6 | **57.1** |
| ResNet-50 b128 FP16 | 460.0 | 258.9 | 308.1 | **227.4** |
| BERT-base b1 x 128 FP32 | 21.3 | 8.94 | 8.11 | **6.64** |
| BERT-base b32 x 128 FP32 | 388.4 | 164.4 | **160.3** | 166.8 |
| BERT-base b8 x 512 FP32 | 508.4 | 176.5 | **172.7** | 173.1 |
| BERT-base b1 x 128 FP16 | 16.8 | 7.43 | 7.47 | **6.57** |
| BERT-base b32 x 128 FP16 | 351.5 | 144.6 | **133.9** | 141.7 |
| BERT-base b8 x 512 FP16 | 473.5 | 176.2 | **144.3** | 149.9 |

The BERT b8 x 512 FP16 row was timed on a busy machine (re-timings spread from 157 to 194 ms).

## DJL examples

DJL's examples on an A10, run unchanged on the jitNN engine, with jitNN's kernels and with vendor
libraries (`scripts/djl-examples`). These are jitNN's times only: the same examples on DJL's
PyTorch and ONNX Runtime engines have not been timed yet.

| Example | jitNN kernels | `--with-native` |
|---|---|---|
| `TrainResnetWithCifar10`, 100 batches of 32 (whole run) | 60.3 s | 39.4 s |
| `TrainMnist`, 1 epoch (whole run) | 7.3 s | 6.2 s |
| `YoloDetection` (yolo11n), per prediction | 24.9 ms | 26.8 ms |

DJL's inference examples give the same results on jitNN as on DJL's PyTorch and ONNX Runtime
engines: `ImageClassification` returns identical probabilities, and `YoloDetection` finds the
frisbee at 0.915 and the dog at 0.657 (ONNX Runtime: 0.917 and 0.661).

## Reproducing

- **The head-to-head.** `JITNN_HOME=<jitNN> scripts/gpu_final.sh <out dir>` runs every framework
  and precision for the given number of rounds (`ROUNDS`, `FRAMEWORKS`). `scripts/gpu_summary.py
  <out dir>/final.txt` then writes the tables above.
- **Exporting and timing alone.** `python scripts/inference.py <dir>` exports the models and times
  PyTorch and ONNX Runtime.
- **The same files through jitNN's importer.** `python <jitNN>/scripts/onnx/inference_onnx.py
  <dir>` writes ONNX Runtime's outputs and timings next to the models, and `./mvnw test
  -Paccel-tests -pl jitnn-onnx -Dtest=OnnxInferenceAccelTest -Djitnn.onnx.inference=<dir>` (in
  jitNN) runs them through `jitnn-onnx`.
- **INT8.** `python <jitNN>/scripts/onnx/int8_onnx.py <dir> <int8 dir>` quantises the models with
  ONNX Runtime (BERT dynamic, ResNet-50 QDQ). The same test with
  `-Djitnn.onnx.inference=<int8 dir> -Djitnn.onnx.inference.match=int8` runs the INT8 files; the
  results are in jitNN's OPERATORS.md, "Quantised models".

## jitNN's own progress

The sections from here to [Known gaps](#known-gaps) measure jitNN's kernels and training steps as
they were improved, on earlier builds and several devices. Where they show PyTorch, it is PyTorch
eager (on CUDA or MPS), so they show where jitNN stood, not the comparison above.

## Baseline kernels

The KernelContext baseline, measured 2026-10-01. Kernel times come from the TornadoVM profiler
(median of 30 replays); wall times include dispatch. The Apple OpenCL profiler's kernel times are
not usable, so OpenCL rows use wall time.

| Kernel | RTX 5070 Ti, CUDA | M4 Pro, Metal | M4 Pro, MPS (PyTorch) |
|---|---|---|---|
| add, 16M elements | 790 GB/s | 235 GB/s | 239 GB/s |
| exp, 16M | 787 GB/s | 225 GB/s | |
| sum, 16M (two-pass split) | 744 GB/s | 203 GB/s | |
| sum axis 0 / axis 1, 4096x4096 | 737 / 754 GB/s | 123 / 137 GB/s | |
| softmax, 4096x4096 | 753 GB/s | 147 GB/s | 183 GB/s |
| transpose, 4096x4096 | 383 GB/s | ~100 GB/s | |
| SGEMM 1024 | 8.2 TFLOP/s | 2.4 TFLOP/s | 3.8 TFLOP/s |
| SGEMM 2048 | 12.7 TFLOP/s | 2.3 TFLOP/s | 5.4 TFLOP/s |

Peaks for reference: RTX 5070 Ti about 896 GB/s; M4 Pro about 273 GB/s.

## MNIST MLP training step

784-256-128-10, batch 128, Adam, 936 steps.

| | CUDA | Metal | OpenCL |
|---|---|---|---|
| Samples/s | 210k | 28.7k | 32.3k |
| Step | 0.61 ms | 4.47 ms | 3.96 ms |
| jitNN host (executor + tracing) | ~0.2 ms | ~0.1 ms | ~0.2 ms |
| Device kernels in the step | 0.29 ms | 0.49 ms | |

On Apple GPUs most of a small model's step is TornadoVM's per-kernel dispatch, about 0.15 ms per
kernel. Fusion took the step from 31 kernels to 22: bias and ReLU in the GEMM epilogue, and a
fused cross-entropy with a one-kernel backward. On CUDA, CUDA-graph replay took the step from
0.73 to 0.61 ms.

## What the performance pass changed

| Change | Effect |
|---|---|
| Register-blocked GEMM, 64x64 and 128x128 | CUDA 3.9 to 12.7 TFLOP/s; Metal 1.0 to 2.2 TFLOP/s |
| Metal simdgroup GEMM | Metal 2.3 TFLOP/s, ahead of the scalar kernels at 1024 |
| Two-pass split reductions | full sum 3.5 to 72-84 GB/s on M4 Pro |
| Softmax row cached in local memory | Metal 97 to 147 GB/s |
| Fused linear and cross-entropy | 31 to 22 kernels per MLP step; Metal and OpenCL steps 22-34% faster |
| CUDA graphs | CUDA MLP step 16% faster |

## Convolution kernels (M4 Pro, Metal; batch 64)

| Kernel | Forward | Input gradient | Weight gradient | PyTorch MPS forward |
|---|---|---|---|---|
| conv 3x3, 64 channels, 28x28 | 1.9 TFLOP/s | 1.8 TFLOP/s | 1.4 TFLOP/s | 6.1 TFLOP/s |
| conv 3x3, 128 channels, 14x14 | 1.6 | 1.6 | 1.6 | 6.1 |
| conv 3x3, 256 channels, 7x7 | 1.6 | 1.8 | 1.9 | 5.0 |
| conv 1x1, 96 to 576 channels, 7x7 | 1.7 | 1.2 | 1.3 | |
| depthwise 3x3, 576 channels, 7x7 | 0.32 | 0.30 | 0.09 | |

BatchNorm training runs at 196 GB/s and max pooling at 240 GB/s (kernel time).

## CNN training steps (MNIST, batch 64, Adam)

| | Metal | OpenCL (M4 Pro) | CUDA (RTX 5070 Ti) | CUDA (A10) | PyTorch MPS |
|---|---|---|---|---|---|
| ResNet-18 (11.2M parameters, 268 kernels) | 165 ms | 162 ms | 160 ms | 65.6 ms | 54 ms |
| MobileNetV2 (2.2M parameters, 515 kernels) | 148 ms | 138 ms | | 46.7 ms | 62 ms |

The RTX 5070 Ti figure was measured before the TornadoVM fix for result reads from multi-graph
plans (TornadoVM#1159), which the A10 runs include.

On CIFAR-10 (3x32x32 inputs, batch 64, one epoch), steady-state steps:

| | Metal (M4 Pro) | OpenCL (M4 Pro) | CUDA (A10) |
|---|---|---|---|
| ResNet-18 | 189 ms (339 samples/s) | 192 ms (333 samples/s) | 71.7 ms (892 samples/s) |
| MobileNetV2 | 153 ms (418 samples/s) | 139 ms (462 samples/s) | 39.1 ms (1,639 samples/s) |

## Transformer training steps (batch 16 x 128 tokens, 4 layers of 128, AdamW, clipping)

Steady-state steps of the transformer gates, before and after the transformer performance work
(split-K, fused attention, fewer launches, tensor cores):

| | Metal (M4 Pro) | OpenCL (M4 Pro) | CUDA (A10) |
|---|---|---|---|
| GPT-2 (0.84M parameters) | 95 → 87 ms | 92 → 51 ms | 21.7 → 11.7 ms |
| Llama-style (0.87M parameters) | 93 → 88 ms | 85 → 53 ms | 27.8 → 13.8 ms |
| BERT, masked LM (0.86M parameters) | 107 → 101 ms | 96 → 57 ms | 22.7 → 13.3 ms |
| GPT-2, BF16 autocast | 147 → 90 ms | 96 → 54 ms | 14.1 → 4.7 ms |
| Llama, FP16 autocast with loss scaling | 210 → 99 ms | 119 → 67 ms | 29.9 → 11.9 ms |
| BERT, FP16 autocast with loss scaling | 218 → 104 ms | 127 → 63 ms | 15.2 → 6.4 ms |

The loss curves are unchanged: every gate still matches PyTorch to four digits (FP32) or within
0.1% (mixed precision).

What changed, found with the per-operator profile (`TransformerBenchAccelTest` with
`-Djitnn.test.profile=true`, `JitnnRuntime.kernelBreakdown()`):

| Change | Effect (GPT-2 step) |
|---|---|
| Split-K for weight gradients: A^T B with K = 2048 tokens and a 128-512 output used 4-32 work-groups | those GEMMs 3x faster; device time 82 → 58 ms on Metal |
| Fused attention (FlashAttention-style tiling, online softmax, deterministic backward with recomputation; thread per output element, padded local rows) | scores never stored; attention kernels 30 → 13 ms on Metal |
| Clipping and loss unscaling inside the optimiser update, from one gradient-statistics operator (one reduction per gradient) | 555 → 377 launches |
| Strided attention: the fused kernels read q, k, v from the packed projection (or [B, T, H, d]) and write the merged heads; RoPE on [B, T, H, d] | no permutes, splits or merges around attention; 377 → 317 launches |
| Half-precision operands on Metal's simdgroup matrix units | mixed precision no slower than FP32 on Metal |
| Multi-tensor optimiser step (4 parameters per launch) and gradient statistics (8 gradients per launch) | fewer launches; CUDA GPT-2 12.7 → 11.8 ms |
| Tensor-core GEMMs on CUDA for FP16/BF16 operands (every transpose, split-K) | CUDA GPT-2 BF16 5.8 → 4.7 ms, BERT FP16 7.5 → 6.4 ms |

A step of these small models is still dominated by the number of kernels on Apple GPUs (about
0.15 ms of TornadoVM dispatch each). On the A10, with CUDA graphs, a GPT-2 step spends 7.5
ms in 301 kernels; the GEMMs are about 3 ms of it, the attention kernels 1.4 ms, and the
optimiser and gradient-statistics kernels the rest of the non-GEMM time.

Half-precision GEMMs on the A10 run on tensor cores (`mma.sync` m16n8k16, FP32 accumulation) with
a 128x128 pipelined tile adapted from jitllm, on strided operands so every transpose and the
split-K weight gradients use it. Products whose M and N are not multiples of 128 (or K not a
multiple of 16) fall back to the generic tiles. TFLOP/s, `BaselineBenchAccelTest`,
`-Djitnn.tensorCores=false` vs the default:

| A10, square | NN FP16 | NN BF16 | A B^T FP16 | A B^T BF16 |
|---|---|---|---|---|
| 1024 | 4.2 → 12.7 | 4.2 → 11.3 | 3.7 → 14.2 | 3.8 → 14.5 |
| 2048 | 5.0 → 30.1 | 5.0 → 29.4 | 4.4 → 33.1 | 4.5 → 33.3 |
| 4096 | 5.0 → 30.1 | 5.1 → 30.6 | 4.4 → 33.1 | 4.4 → 33.8 |

Device memory for intermediates, with and without buffer reuse:

| Plan | Without reuse | With reuse |
|---|---|---|
| ResNet-18 training step | 819 MB | 463 MB |
| MobileNetV2 training step | 1,965 MB | 1,091 MB |
| MobileNetV2 evaluation, batch 250 (`Grad.inference`) | 3,810 MB | 427 MB |

## Generative and recurrent training steps (A100)

Steady-state steps of the generative and recurrent gates, PyTorch 2.14 with cuDNN (TF32 off) against jitNN, both
reading the loss back every step:

| Gate | PyTorch (CUDA) | jitNN, CUDA | jitNN, OpenCL |
|---|---|---|---|
| VAE, MNIST, batch 128 | 3.4 ms | 2.2 ms | 5.3 ms |
| DCGAN, MNIST, batch 64 (one D and one G step) | 7.2 ms | 7.5 ms | 14.0 ms |
| U-Net, MNIST, batch 32 | 5.7 ms | 7.8 ms | 12.9 ms |
| LSTM LM, 2 layers of 256, 32 x 64 tokens | 6.6 ms | 36.7 ms | 50.0 ms |
| GRU LM, 2 layers of 256, 32 x 64 tokens | 6.3 ms | 28.4 ms | 40.2 ms |

The recurrent layers were the gap in these runs: each timestep was one kernel (one thread per
hidden unit, its gate dot products as plain loops), so a step launched 4 T kernels for two layers
and read W_hh from memory every timestep, where cuDNN keeps it on chip in a persistent kernel.
LSTM layers of up to 512 hidden units and 256 rows now run the whole sequence in one launch, a
work-group per batch row, forward and backward (`-Djitnn.rnn`, see
[CONFIGURATION.md](https://github.com/beestream-ai/jitNN/blob/main/docs/CONFIGURATION.md#kernel-variants)); the LSTM row above predates that. GRU layers
still launch per timestep.

On the A100, tensor-core GEMMs reach 55 TFLOP/s (FP16 and BF16, 4096, A B) and 66 TFLOP/s (A B^T);
GPT-2 under BF16 autocast trains at 4.6 ms per step.

## Data-parallel training (2x A10)

Two NVIDIA A10s with no peer-to-peer link (NCCL goes through host shared memory), jitNN's kernels
(`-Djitnn.native=off`), SGD with momentum, the same batch on every device, median step of 30
(`DataParallelBenchAccelTest`, one run per mode for ResNet-50).

| Model | Batch per device | 1 device | 2 devices, host collective | 2 devices, NCCL | NCCL scaling |
|---|---|---|---|---|---|
| ResNet-18, 32 x 32, 10 classes | 128 | 67.0 ms, 1910 samples/s | 192.8 ms, 1328 samples/s | 69.7 ms, 3674 samples/s | 1.92x |
| ResNet-50, 224 x 224, 1000 classes | 32 | 213.0 ms, 150 samples/s | 494.3 ms, 129 samples/s | 224.0 ms, 286 samples/s | 1.91x |

With cuBLAS (`-Djitnn.native=cublas`), ResNet-18 scales 1.90-1.95x over six runs. The host
collective is slower than one device: every gradient goes to the host and back. NCCL keeps the
gradients on the GPUs and reduces them in one call per step, inside each rank's plan.
ResNet-50 at batch 32 needs `-XX:MaxDirectMemorySize` above the 32 GB default for two ranks: each
rank's training step is one plan, and TornadoVM keeps a host copy of every device buffer.

## Fusion: kernels and memory traffic

`-Djitnn.fuse=true` (the default) against `false`, RTX 5070 Ti, TornadoVM develop 801ba0098,
jitNN's kernels (`-Djitnn.native=off`), FP32, medians. Kernels and MB are per call, from
`JitnnRuntime.trafficStats()`: MB counts each operator's input and output tensors once, the least it
can read and write.

| Workload | Kernels | MB | Time |
|---|---|---|---|
| ResNet-50 inference b1 | 200 to 131 (-35%) | 394 to 261 (-34%) | 1.97 to 2.00 ms |
| ResNet-50 inference b32 | 181 to 112 (-38%) | 9435 to 5177 (-45%) | 28.5 to 24.2 ms (-15%) |
| ResNet-50 inference b128 | 181 to 112 (-38%) | 37433 to 20400 (-46%) | 116.8 to 95.1 ms (-19%) |
| BERT-base inference b1 x 128 | 172 to 160 (-7%) | 618 to 580 (-6%) | 4.41 to 4.45 ms |
| BERT-base inference b32 x 128 | 124 to 112 (-10%) | 6240 to 5032 (-19%) | 76.3 to 75.0 ms (-2%) |
| BERT-base inference b8 x 512 | 124 to 112 (-10%) | 6243 to 5035 (-19%) | 84.5 to 83.2 ms (-2%) |
| ResNet-18 training step, b128 | 344 to 327 (-5%) | 5832 to 5387 (-8%) | 31.06 to 31.15 ms |

Nsight Compute's DRAM bytes over the same calls (sum of `dram__bytes_op_read` and
`dram__bytes_op_write` over the call's kernels, CUDA graphs off) confirm the reductions: ResNet-50
b32 8395 to 5483 MB (-35%), BERT b32 4433 to 3460 MB (-22%). They differ from the counts because
the 64 MB L2 cache serves part of the traffic and kernels re-read tiles. ResNet-50 gains most:
BatchNorm folds into the convolutions and the bias, residual add and ReLU into their epilogues.
In BERT the products dominate and fusion only joins their neighbours.

The fused element-wise chains that remain in training (gradient chains, mostly two operations)
run as kernels specialised per chain at compile time (`fusedProgram1` to `6`): an interpreter
kernel over the same chains made the ResNet-18 step 8% slower than not fusing.

## Autotuning

`-Djitnn.autotune=on` once (the tuning pass), then `use`; jitNN's kernels (`-Djitnn.native=off`),
FP32, medians, off and `use` alternated twice (the runs agree within 1%). The A10 also has an
offline GEMM table; the RTX 5070 Ti has none, so its rules were measured on other GPUs.

| Workload | A10 off | A10 autotuned | RTX 5070 Ti off | RTX 5070 Ti autotuned |
|---|---|---|---|---|
| BERT-base b32 x 128 | 127.2 ms | 107.9 ms (-15%) | 73.5 ms | 48.7 ms (-34%) |
| BERT-base b8 x 512 | 140.2 ms | 120.3 ms (-14%) | 79.3 ms | 54.6 ms (-31%) |
| BERT-base b1 x 128 | 7.25 ms | 7.01 ms (-3%) | 4.67 ms | 4.09 ms (-12%) |
| ResNet-50 b32 | 48.9 ms | 48.4 ms (-1%) | 24.8 ms | 24.6 ms (-1%) |
| ResNet-50 b128 | 189.8 ms | 189.0 ms | 96.2 ms | 96.0 ms |
| ResNet-18 training, b128 | 1830 samples/s | 1874 samples/s (+2.4%) | 3810 samples/s | 3870 samples/s (+1.6%) |

The BERT gain is its linear layers (4096 x 768 to 3072 products), which take 128 x 128 tiles
instead of the rule's 64 x 64, and its layer norms. ResNet's convolutions keep the rules' variants.
The tuning pass took 30-40 s for the training step and 70-100 s for the two inference models
(54 decisions per device), once.

## Compile time

The first call of each plan compiles its kernels. TornadoVM `develop` compiles them with its TC
compiler, which took 33.0 s for the 3867 kernels of jitNN's golden tests on an RTX 5070 Ti host,
against 12.5 s with the Graal-based compiler it replaced. beehive-lab/TornadoVM#1281 brings that to
8.1 s with the same generated code; the golden tests then run in 13.3 s instead of 40.2 s.
`-Djitnn.verbose=true` prints each plan's first-execution time, split into compiler and driver time.

## Known gaps

Against PyTorch and ONNX Runtime (the A100 run of 2026-11-19):

- **TF32 is the widest gap.** Inference runs at 0.55-0.95x and training at 0.65-0.76x, worst at
  small batch (ResNet-50 b1 0.55x, BERT-base b1 0.67x). TF32 is PyTorch's default for
  convolutions, so it is what a user comparing defaults sees first.
- **ResNet-50 in FP16** runs at 0.73-0.83x: jitNN's convolutions trail cuDNN's.
- **cuDNN kernel choice.** jitNN times three of cuDNN's candidate kernels per convolution shape.
  `-Djitnn.native.cudnnFusedConv=all` times every one: ResNet-50 TF32 inference on the A100 goes
  from 0.77x to 0.83x of PyTorch at batch 32 and from 1.03x to 1.06x at batch 128 (TornadoVM
  8.2.0), but the first call of each batch size takes 4.6-12.4 s instead of 0.5 s.
- **Strict FP32 inference** runs at 0.81-0.93x, except ResNet-50 at batch 1, where jitNN leads (1.22x).
- **Device memory on large CNN batches.** ResNet-50 at b128 holds 8.7-12.4 GB against 2.9-7.1 GB
  for ONNX Runtime.
- **Coverage of the comparison.**
  - It was run only on an A100. The RTX 5070 Ti and M4 Pro tables use the earlier method, and no
    inference GPU (L4, T4, A10) or H100 has been measured under the new one.
  - TensorRT was not run.
  - ONNX Runtime ran BERT without CUDA graphs, so its BERT rows understate it.
  - The CPU backend has not been compared with PyTorch or ONNX Runtime on a CPU.
  - DJL's examples have been timed only on the jitNN engine.

jitNN's own kernels and runtime:

- **Convolutions on Metal.** They run on the same register-blocked tiles as the GEMM and share
  its ceiling: about 30% of MPS.
- **Metal GEMM** is about 42% of MPS. Every tile shape, and the simdgroup path, plateaus at
  2.2-2.3 TFLOP/s; getting further needs vector loads, double buffering and larger SIMD-group
  tiles.
- **Metal transposes and strided reductions** sit at 100-140 GB/s.
- **Dispatch on Apple GPUs.** A CNN step there is dominated by TornadoVM's per-kernel dispatch
  cost.
- **GRU steps** are 4-5x slower than cuDNN (one kernel per timestep; see above). LSTM layers now
  run fused, but have not been measured against cuDNN again.
- **Cold start.** The first call of a large model compiles its kernels: 1.5-10 s for ResNet-50
  and BERT-base above, about 9.6 s for YOLO11n through DJL. Later calls of the same shapes replay
  the compiled plan, and a reloaded model reuses the plans of a closed one.
- **MLX epilogues.** With MLX, the bias and activation after MLX's products and convolutions run
  as separate jitNN kernels: TornadoVM's MLX binding has no epilogues.
- **cuDNN math.** cuDNN convolutions use TF32 on Ampere and newer GPUs, as PyTorch's do by
  default. Under `-Djitnn.native=auto` FP32 convolutions go to cuDNN only with
  `-Djitnn.native.tf32=true`. Naming `cudnn` in `-Djitnn.native` sends them there regardless; set
  `NVIDIA_TF32_OVERRIDE=0` for FP32 arithmetic.
- **Gradient all-reduce.** In data-parallel training it does not overlap the backward pass: a
  rank's plan runs on one TornadoVM stream.
- **FFTs and decompositions.** The Fourier transforms are direct O(n^2) DFTs, and the matrix
  decompositions use one work-group per matrix: fine for the sizes inside models, slow for large
  inputs.
