# NVIDIA A100, CUDA, 2026-12-17, jitNN kernels only

jitNN with no vendor library: every operator runs as a jitNN kernel that TornadoVM compiles at run
time (`-Djitnn.native=off`), with `LD_LIBRARY_PATH` empty, so no cuBLAS, cuDNN or other CUDA library
is loaded; every run reports `0 library calls`. Same machine, jitNN (`develop`, `abf3ce6`) and
TornadoVM 8.3.0 as [cuda-2026-12-17](../cuda-2026-12-17), which has the PyTorch and ONNX Runtime
numbers to compare with.

- Inference: `InferenceBenchAccelTest` with `-Djitnn.bench.inference=true -Djitnn.bench.only=`
  (every model and shape in one JVM), `NVIDIA_TF32_OVERRIDE=0`, three rounds. jitNN's kernels have no
  TF32 mode, so there are FP32 and FP16 (`_fp16h`, FP16 weights and activations) rows only.
- Training: `ModelProfileAccelTest` on ResNet-50 (CIFAR-10, batch 32), BERT-base (8 x 128) and GPT-2
  (8 x 256), FP32, three rounds.
- `final.txt`: every timed row, with each run's kernel count and device traffic (`[traffic]`).
- `logs/`: the training results per round.
