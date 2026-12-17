# jitNN benchmarking

Benchmarks of [jitNN](https://github.com/beestream-ai/jitNN) against PyTorch and ONNX Runtime, the
tools that run them, and their results. The tools can also time TensorRT and DJL's own engines;
neither is in the published results yet. The numbers and how they were taken are in
[PERFORMANCE.md](PERFORMANCE.md).

## Latest results

NVIDIA A100 80GB PCIe, 2026-12-17: jitNN (`develop`, `abf3ce6`) on TornadoVM 8.3.0 against PyTorch
2.14 (`torch.compile`) and ONNX Runtime 1.30 (CUDA provider). Milliseconds from host input to host
output, median of three interleaved rounds; lower is better, fastest in bold. The last column is
jitNN's speedup, the faster of the other two's time over jitNN's: above 1 means jitNN is faster.

**Inference**

| Model | Batch | Precision | jitNN | PyTorch | ONNX Runtime | jitNN speedup vs best |
|---|---|---|---|---|---|---|
| ResNet-50 | 1 | FP32 | **2.37** | 4.39 | 3.35 | 1.41x |
| ResNet-50 | 32 | FP32 | 23.72 | 20.11 | **20.05** | 0.85x |
| ResNet-50 | 128 | FP32 | 82.49 | **71.73** | 78.84 | 0.87x |
| ResNet-50 | 1 | TF32 | 1.85 | 1.73 | **1.19** | 0.64x |
| ResNet-50 | 32 | TF32 | 9.95 | **8.26** | 9.58 | 0.83x |
| ResNet-50 | 128 | TF32 | **30.23** | 30.31 | 35.17 | 1.00x |
| ResNet-50 | 1 | FP16 | 1.17 | 1.21 | **0.94** | 0.80x |
| ResNet-50 | 32 | FP16 | 5.64 | **4.23** | 5.47 | 0.75x |
| ResNet-50 | 128 | FP16 | 17.30 | **14.48** | 20.08 | 0.84x |
| BERT-base | 1 x 128 | FP32 | 3.22 | **2.96** | 3.43 | 0.92x |
| BERT-base | 32 x 128 | FP32 | 47.98 | **46.47** | 50.33 | 0.97x |
| BERT-base | 8 x 512 | FP32 | 53.65 | **49.38** | 56.36 | 0.92x |
| BERT-base | 1 x 128 | TF32 | 1.73 | **1.47** | 2.53 | 0.85x |
| BERT-base | 32 x 128 | TF32 | 12.33 | **11.06** | 14.21 | 0.90x |
| BERT-base | 8 x 512 | TF32 | **14.36** | 14.74 | 16.67 | 1.03x |
| BERT-base | 1 x 128 | FP16 | **1.02** | 1.18 | 2.42 | 1.16x |
| BERT-base | 32 x 128 | FP16 | **5.71** | 5.82 | 8.71 | 1.02x |
| BERT-base | 8 x 512 | FP16 | **6.14** | 6.21 | 10.20 | 1.01x |

**Training**, milliseconds per step (forward, backward, optimiser), against PyTorch

| Workload | Precision | jitNN | PyTorch | jitNN speedup vs PyTorch |
|---|---|---|---|---|
| ResNet-50, CIFAR-10, batch 32, SGD | FP32 | **28.54** | 31.56 (eager) | 1.11x |
| ResNet-50, CIFAR-10, batch 32, SGD | TF32 | 15.64 | **11.30** (compiled) | 0.72x |
| BERT-base, batch 8 x 128, Adam | FP32 | 40.68 | **38.44** (compiled) | 0.94x |
| BERT-base, batch 8 x 128, Adam | TF32 | 14.77 | **12.08** (compiled) | 0.82x |
| GPT-2 (124M), batch 8 x 256, Adam | FP32 | 105.36 | **99.59** (compiled) | 0.95x |
| GPT-2 (124M), batch 8 x 256, Adam | TF32 | 34.98 | **27.04** (compiled) | 0.77x |

FP32 is strict (TF32 off everywhere); jitNN's FP32 rows are its faster of own kernels and
`-Djitnn.native=auto`, TF32 rows add `-Djitnn.native.tf32=true`, FP16 rows run the whole model in
half precision. ONNX Runtime runs BERT without CUDA graphs on this host (its build fails with them).
Against the 2026-12-11 run (same TornadoVM), jitNN's times are within 1.3% on every row but BERT-base b1 x 128 TF32 (1.67 to 1.73 ms);
the other speedups that moved did so with PyTorch: BERT-base b1 FP16 from 1.22x to 1.16x (PyTorch 1.23 to
1.18 ms), and BERT-base 32 x 128 FP16, now the fastest of the three (1.02x).
Setup, first-call times, peak memory, jitNN on its own kernels only, and the raw data:
[PERFORMANCE.md](PERFORMANCE.md#nvidia-a100-80gb-pcie-2026-12-17) and
[results/a100/cuda-2026-12-17](results/a100/cuda-2026-12-17).

## Layout

| Path | Content |
|---|---|
| [PERFORMANCE.md](PERFORMANCE.md) | Inference, training, per-kernel, fusion, autotuning, multi-GPU and compile-time results on CUDA, Metal and OpenCL |
| `jitnn-bench` | Maven module: the reference workloads captured as traces (`Workloads`), every distinct operator call timed on a device (`KernelBench`), whole training and inference steps (`ModelProfile`), GPU clock monitoring |
| `scripts` | Drivers and the framework side: `inference.py` (PyTorch and ONNX Runtime inference), `gsweep.py` and `gtrain.py` (fastest PyTorch, ONNX Runtime and TensorRT variants), `gpu_final.sh` (the GPU head-to-head) and `gpu_summary.py`, `train_bench.py` (PyTorch training steps), `fp64check.py` and `jerr.py` (output error), `run_kernels.sh` and `run_models.sh` (`jitnn-bench`) with `compare.py`, `rank.py`, `sweep.py` and `nsys_kernels.py` to read their results, `kernels.py` (the same calls through PyTorch), `tune.py` (jitNN's GEMM tuning tables), `run_mac.sh` (Apple silicon), `djl`, `djl-examples` and `trace.py` (DJL), `ceilings` (device peaks) |
| `results` | Raw results per device and date |

## Building

The benchmarks build against an installed jitNN and a TornadoVM SDK:

```bash
source <TornadoVM>/setvars.sh                       # TORNADOVM_HOME
(cd <jitNN> && ./mvnw install -DskipTests)          # jitNN into the local Maven repository
./mvnw install -DskipTests                          # this repository
```

Scripts run from this directory and take the jitNN checkout from `JITNN_HOME` when they need it:
the Python side builds its PyTorch models with jitNN's `scripts/pytorch` (`inference.py`,
`train_bench.py`, and those built on `inference.py`), `gpu_final.sh` and `run_mac.sh` also run
jitNN's own inference benchmark (`InferenceBenchAccelTest`), and `tune.py` writes jitNN's tuning
tables:

```bash
JITNN_HOME=<jitNN> scripts/gpu_final.sh <out dir>
scripts/run_kernels.sh 0:0 <out dir>
```

Each script describes its arguments and environment at the top, below the license header.

## Properties

System properties of `jitnn-bench`'s tests (`KernelBenchAccelTest`, `ModelProfileAccelTest`, and the
probes), passed through `-Djitnn.test.extra=...`; `scripts/run_kernels.sh` and `run_models.sh` set them.
jitNN's own options and test properties are in its
[CONFIGURATION.md](https://github.com/beestream-ai/jitNN/blob/main/docs/CONFIGURATION.md).

| Property | Default | Meaning |
|---|---|---|
| `jitnn.kbench` | `false` | run `KernelBenchAccelTest`: every distinct operator call of the benchmark workloads, timed on the device |
| `jitnn.models` | `false` | run `ModelProfileAccelTest`: whole training and inference steps of the workloads |
| `jitnn.kbench.out` | `kernels.jsonl`, `models.jsonl` | result file, appended |
| `jitnn.kbench.label` | empty | free text recorded with every result line, for example the commits |
| `jitnn.kbench.workloads` | empty | comma-separated workload filter (for example `mlp_train_b256`); empty: all |
| `jitnn.kbench.families` | empty | comma-separated operator families (for example `gemm,convolution`); empty: all |
| `jitnn.kbench.from` | `0` | skip the first n calls, to resume a run |
| `jitnn.kbench.only` | empty | comma-separated call indices to run (1-based, in capture order) |
| `jitnn.kbench.warmup`, `jitnn.kbench.calls` | `20`, `100` | warm-up and minimum timed calls per operator call (timed for at least 0.3 s) |
| `jitnn.kbench.steps`, `jitnn.kbench.modelWarmup` | `30`, `10` | timed and warm-up steps per workload of `ModelProfileAccelTest` (with `jitnn.cpu.stats`, it also prints the CPU backend's operators by time) |
| `jitnn.kbench.gpu` | `0` | `nvidia-smi` index of the GPU whose clocks are sampled |
| `jitnn.kbench.minMhz` | `1350` | a timed window is retried when the mean SM clock is below this or the GPU was power or thermal capped |
| `jitnn.kbench.bandwidth`, `jitnn.kbench.fp32`, `jitnn.kbench.half` | `1721e9`, `19.0e12`, `245e12` | peak bytes/s and FLOP/s that the efficiency columns are relative to |
| `jitnn.lstmprobe` | `false` | run `LstmProbeAccelTest`: LSTM training-step times at the shapes of DJL's MNIST LSTM example and two wider ones |
| `jitnn.tileprobe` | `false` | run the CUDA Tile API probes `TileGemmProbeAccelTest` and `TileAttentionProbeAccelTest` |

## License

Apache License 2.0, see [LICENSE](LICENSE). Copyright (c) 2026 Beestream Ltd. Third-party material is listed in [NOTICE](NOTICE).
