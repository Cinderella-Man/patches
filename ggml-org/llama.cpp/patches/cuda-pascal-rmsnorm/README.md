# cuda-pascal-rmsnorm: Qwen3.5 and Qwen3.8 models on a Tesla P100 with CUDA

**What you get:** llama.cpp built for CUDA runs Qwen3.5 / Qwen3.8 models on a Tesla P100 instead of stopping at the
first prompt with `CUDA error: too many resources requested for launch`. No setting needed, and 1-4 % faster than
the way around it so far (`GGML_CUDA_DISABLE_FUSION=1`).

**For:** CUDA on Pascal (sm_60: Tesla P100, Quadro GP100; built for the GTX 10 cards too, sm_61), with models whose RMS
norm llama.cpp fuses with the next matrix multiplication's 8-bit rows (Qwen3.5 / Qwen3.8 and their fine-tunes).

**Needs:** nothing else.

**Upstream:** the same abort on a GTX 10 card (sm_61) is [llama.cpp issue #34949](https://github.com/ggml-org/llama.cpp/issues/34949),
and [PR #34667](https://github.com/ggml-org/llama.cpp/pull/34667) (approved, open on 2026-12-18) adds
`__launch_bounds__(block_size, 1)` to every kernel in `norm.cu`, this one included. This folder goes when it merges.

## Measured

A Tesla P100 16 GB (CUDA 12.4, built for sm_60), Qwen3.8-27B Q4_K_S, `llama-bench -p 512,2048 -n 128 -r 5`, the rest of
the model in system RAM (`-fitt 1024`), tokens per second:

| | prompt (512) | prompt (2,048) | generation |
|---|---|---|---|
| llama.cpp as it is | stops: `too many resources requested for launch` | | |
| with `GGML_CUDA_DISABLE_FUSION=1` | 144.9 | 224.4 | 13.49 |
| **this patch** | **146.1** | **228.0** | **14.06** |

Qwen3-8B Q4_K_M (never affected): 689 / 40.8 with fusion off, 694 / 42.2 with this patch and fusion on. The same
27B split by layers across an Arc B580 (Vulkan) and the P100 (CUDA), two thirds on the B580: 413.6 / 12.83 with fusion
off, 420.3 / 13.37 with this patch.

Quality: perplexity of the 27B (4 chunks of 512 tokens, 50 of its 65 layers on the P100) 3.5756 with this patch
(fusion on), 3.5927 with fusion off, 3.5611 on the same card through Vulkan, each +/- 0.28: the three ways round
differently, none stands out. The bound itself changes no arithmetic. llama.cpp's own RMS_NORM tests pass on the P100
(121 of 121 against the CPU); they do not cover the 8-bit variant.

## What it changes

The variant of `rms_norm_f32` that also writes 8-bit (q8_1) rows for the next matrix multiplication runs 1,024
threads a block, and compiled for sm_60 it took 72 registers a thread: 73,728, more than a block may use, so every
launch failed. `__launch_bounds__(block_size)` on the kernel tells the compiler the block size, and it fits the
kernel in 64 registers (`cuobjdump --dump-resource-usage`: 72 -> 64; its bfloat16 twin 72 -> 63). One line.

The most registers any 1,024-thread instance of `rms_norm_f32` takes, `norm.cu` built per architecture with CUDA 12.4
(76 instances each):

| | sm_60 | sm_61 | sm_70 | sm_75 | sm_86 | sm_89 |
|---|---|---|---|---|---|---|
| without the bound | **72** | **72** | **70** (the bfloat16 one) | 64 | 62 | 62 |
| with it | 64 | 64 | 64 | 64 | 64 | 64 |

Above 64 a 1,024-thread launch fails. On sm_70 only the bfloat16-input variant is over, which ordinary models do not
use. From sm_75 on nothing failed before; the machine code there changes too (the compiler gets the block size), not
measured for speed.
