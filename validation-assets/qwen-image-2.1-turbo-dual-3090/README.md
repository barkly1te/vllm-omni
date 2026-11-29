# Qwen-Image-2.1-Turbo on two RTX 3090 GPUs

Three separate processes ran the vLLM-Omni offline text-to-image example at
`35604ade22ed1396ffb4748c3ad294b668397eba`. The runtime used two RTX 3090 GPUs
with 24 GiB each and NVLink, NVIDIA driver 580.65.06, Ubuntu 22.04.5 LTS,
Python 3.12.15, PyTorch 2.14.0+cu130, vLLM 0.34.0, Diffusers 0.42.0, and
Transformers 5.22.0. The host had 376 GiB of RAM.

| Run | Generation (s) | Full command (s) | GPU 2 peak (GiB) | GPU 3 peak (GiB) | Host peak (GiB PSS) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 24.9860 | 136.937 | 21.087 | 21.087 | 84.054 |
| 2 | 24.9836 | 133.579 | 21.087 | 21.087 | 84.052 |
| 3 | 25.2525 | 133.963 | 21.087 | 21.087 | 84.053 |

Generation time is the example's `Total generation time` after engine startup
and warmup. Full command time includes startup, warmup, PNG writing, and
shutdown. NVML sampled device memory. Host memory is the sum of the process
tree's proportional set sizes. The target intervals were 250 ms for NVML and
750 ms for PSS. The longest observed interval was 3.567 s. The table
reports the highest observed sample for each memory metric.

All runs completed the checkpoint's eight denoising steps and produced the
same 1024×1024 RGBA PNG. [Generated sample](./t2i.png)

The prompt was "A ceramic teapot on a wooden table". The run used seed 42,
BF16, eager execution, Ulysses SP=2, and model-level CPU offload. The PNG
SHA-256 was `07b6d0d43bfda87060327e646107e6b3eaf57909085007304e963eac5a6f23e0`.

For the per-run samples and command, see [metrics.json](./metrics.json) and
[measure.py](./measure.py). To reproduce the measurements, run `measure.py`
from a vLLM-Omni checkout with `nvidia-ml-py` and `psutil` installed. Set
`--model` to the local Turbo checkpoint, `--gpus` to two idle RTX 3090 GPU
indices, `--runs 3`, and `--output` to a new directory.
