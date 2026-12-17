# cuda-allreduce-q8: prompt sums sent as 8-bit numbers (experimental)

**What you get:** with `-sm tensor` on cards linked by CUDA P2P, faster prompts: the cards send each other the large
sums as 8-bit numbers instead of 16-bit. Three RTX 3090s: prompts +24 %; two: +13 %. Generation does not change.

**For:** two or more NVIDIA cards with CUDA P2P between every pair, CUDA with NCCL, `-sm tensor`. On GeForce cards P2P
needs a patched driver; [how-to-enable-p2p-on-nvidia-gpus](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)
has the steps.

**Needs:** `cuda-allreduce-lanes` and `tp-async-allreduce` (`apply.sh` adds them). Off until you set
`GGML_CUDA_ALLREDUCE=q8`.

## Measured

Three RTX 3090s with CUDA P2P (one behind the X570 chipset), Qwen3.8-27B Q8_0, `-sm tensor`, pp2048 `-r 5`, tokens/s,
two rounds:

| cards | NCCL (16-bit) | **q8** |
|---|---|---|
| three | 1,892 / 1,883 | **2,346 / 2,356 (+24.4 %)** |
| two | 2,015 / 2,006 | **2,287 / 2,279 (+13.5 %)** |

Quality, three cards, 16 x 512 tokens, against sending exact 32-bit sums: mean KL divergence 0.00059 for q8, 0.00056
for llama.cpp's default 16-bit exchange; perplexity 6.3561 (exact 6.3554, default 6.3574). So it costs about what the
default exchange already costs.

## Use it

```bash
GGML_CUDA_ALLREDUCE=q8 build/bin/llama-server -m model.gguf -ngl 99 -sm tensor -ub 2048
```

- `GGML_CUDA_AR_Q8_MIN_NE=<values>`: sums from this size go as 8-bit (default 1M values); smaller ones through NCCL.
- `GGML_CUDA_AR_Q8_MODE=owner` (default), `ring`, `owner3`: how the parts travel. `owner` was fastest on three cards.
- `GGML_CUDA_AR_Q8_ROTATE=0`: without the rotation that halves the rounding loss (no speed difference).
- `GGML_CUDA_AR_Q8_BITS=4`: 4-bit numbers in the ring; too lossy in our tests, for experiments only.

## Limits

- Experimental: tested on one machine, three RTX 3090s, one model.
- GTX 10 cards and the Tesla P100: it builds for them (since 2026-12-17), but I haven't run it on two of them.
- Needs CUDA P2P between every pair, and all cards in one process.
- Sums whose size is not a multiple of 1,024 values go through NCCL.

## What it changes

A new `ggml/src/ggml-cuda/allreduce-q8.cu` and the `q8` route in `ggml-cuda.cu`. Each 32 values travel as 8-bit
integers with one 16-bit scale, after a fixed sign flip and Walsh-Hadamard rotation that every card undoes the same
way, so all cards end with identical sums. Seven commits.
