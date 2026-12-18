# llama.cpp patches

[![Daily check against llama.cpp master](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml/badge.svg)](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml)

**What you get:** a faster llama.cpp, built from the newest llama.cpp code. Up to 25 % faster generation for i-quant
models on Vulkan, faster prompts when one model is split across two or more cards (`-sm tensor`), a slower second
card that speeds up generation without slowing prompts.

**Who it is for:** you build llama.cpp yourself, with Vulkan or CUDA, on Linux.

**What you need first:** `git`, `bash`, and a llama.cpp clone (`git clone https://github.com/ggml-org/llama.cpp`).

**No build at all:** [llama.cpp with NCCL, ready to run](NCCL.md): Linux downloads for two or three NVIDIA cards,
plain or with every patch here. llama.cpp's own Linux downloads leave NCCL out.

Each patch is a small change to llama.cpp, kept as plain `git` patch files. You pick the ones you want and apply them
to the llama.cpp you have. Then you build llama.cpp as usual. A check runs every day against llama.cpp's newest code:
the badge above is green when every patch still applies, builds, and passes llama.cpp's own tests.

## The patches

| Patch | What it does for you | Measured | Status |
|---|---|---|---|
| [vulkan-iq-mmvq](patches/vulkan-iq-mmvq) | Vulkan: faster generation for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_NL models | Qwen3.8-27B UD-IQ3_XXS on an RTX 3080: 36 → 45 tokens/s (CUDA: 47); Radeon RX 6800 XT: one answer as before, four at once +43 % | stable |
| [vulkan-allreduce-shared-vram](patches/vulkan-allreduce-shared-vram) | Vulkan, `-sm tensor`: the cards add their results in each other's video memory, not in system RAM | RTX 3080 + Radeon RX 6800 XT, against llama.cpp master: prompts +14-22 %, generation +2-4 %; Tesla V100 + RTX 3090: prompts +18 %; Arc B580 + Tesla P100: prompts 2.7 times | stable, needs a driver option |
| [vulkan-early-exit](patches/vulkan-early-exit) | Vulkan: no crash when llama.cpp exits on NVIDIA's 615 driver | RTX 3090, empty shader cache: 9 crashes in 80 runs → 0 in 30; `llama-bench` 2 in 10 → 0 | stable |
| [vulkan-gp100-no-intdot](patches/vulkan-gp100-no-intdot) | Vulkan on a Tesla P100: prompts 12 times faster, without a setting that slows the other cards | Qwen3-8B on a Tesla P100: 40 → 503 tokens/s, generation 48 → 50; an Arc B580 beside it keeps its 67.5 (54.9 with the old setting) | experimental |
| [cuda-pascal-rmsnorm](patches/cuda-pascal-rmsnorm) | CUDA on a Tesla P100: Qwen3.5 / 3.8 models run instead of stopping with `too many resources requested for launch` | Qwen3.8-27B on a Tesla P100: stops → 228 tokens/s prompts, 14.1 generation (1-4 % faster than with fusion switched off) | experimental |
| [cuda-allreduce-lanes](patches/cuda-allreduce-lanes) | CUDA, `-sm tensor`: prompts at NCCL's speed and generation at llama.cpp's own all-reduce speed, together | Tesla V100 + RTX 3090: prompts 726 tokens/s (llama.cpp's own: 647), generation 34.7 (NCCL: 33.2) | stable |
| [tp-async-allreduce](patches/tp-async-allreduce) | CUDA, `-sm tensor` on two cards: the cards exchange results while they compute (Qwen3.5 / 3.8 models) | Tesla V100 + RTX 3090: prompts +9 %; two RTX 3090s: +1 to 5 % | stable |
| [tp-split-warning](patches/tp-split-warning) | `-sm tensor`: a warning, with a split that fits, when your cards have different free memory | two RTX 3090s, one partly in use: the suggested split runs | stable |
| [cuda-allreduce-q8](patches/cuda-allreduce-q8) | CUDA, `-sm tensor` with CUDA P2P: prompt sums sent as 8-bit numbers | three RTX 3090s: prompts +24 %; two: +13 % | experimental |
| [llama-outputs-cap](patches/llama-outputs-cap) | `llama-bench` measures what `llama-server` can run: it stops setting aside one row of results per prompt token (4 GB at 4,096-token batches for Qwen3.8) on the card with the output layer, which `llama-server` never needs | RTX 3080 + Radeon RX 470 with sched-offload-peer, `llama-bench` at 4,096-token batches: out of memory → 1,093 tokens/s | experimental |
| [sched-offload-peer](patches/sched-offload-peer) | Layer split with a slower second card: the fast card does the prompt work, so the second card speeds up generation without slowing prompts | RTX 3080 + Radeon RX 470: prompts 197 → 859 tokens/s (1,089 with 4,096-token batches) at 24.6 tokens/s generation, ahead of the RTX 3080 alone at both (at best 882 / 7.9 set up for prompts, 433 / 10.9 for generation); RTX 3060 + GTX 1070 Ti (two NVIDIA cards): 354 → 447 tokens/s at 15.6 generation (RTX 3060 alone: 490 / 6.0), with 4,096-token batches | experimental |
| [offload-peer-vramshare](patches/offload-peer-vramshare) | With sched-offload-peer and VRAMShare: the fast card reads the old card's weights straight from its memory (no CPU, no RAM), optionally overlapped with compute | RTX 3080 (PCIe 3.0 x4) + Radeon RX 470: prompts 882-888 against 859 through RAM; built for faster links | experimental |

"Experimental" means newer, measured on one machine, with known limits; each patch's page says what was tested. Every patch changes nothing until you use what it is for (Vulkan, `-sm tensor`, layer split, or a setting).
Some need others; `apply.sh` adds those for you:

- `tp-async-allreduce` needs `cuda-allreduce-lanes`.
- `cuda-allreduce-q8` needs `cuda-allreduce-lanes` and `tp-async-allreduce`.
- `sched-offload-peer` needs `llama-outputs-cap`.
- `offload-peer-vramshare` needs `sched-offload-peer` and `vulkan-allreduce-shared-vram`.

## Retired

- **vulkan-allreduce-host-shrink** (2026-12-10): llama.cpp fixed the same slowdown its own way the same day
  ([PR #34027](https://github.com/ggml-org/llama.cpp/pull/34027): no imported system memory on AMD cards), so it is out
  of the series. Its folder stays, with the measurements.

## Apply and build

1. Get both repositories side by side, and update llama.cpp to its newest code:

   ```bash
   git clone https://github.com/ggml-org/llama.cpp
   git clone https://github.com/Cinderella-Man/patches
   cd llama.cpp
   git switch master && git pull
   ```

2. Apply the patches you want, on a branch of their own (`patched`):

   ```bash
   ../patches/ggml-org/llama.cpp/apply.sh --branch patched vulkan-iq-mmvq
   ```

   Name several patches, or use `--all` for all of them. `--list` shows them. Each patch becomes one or more commits.

   Expected: `Applied 1 patch(es) on <commit> as 1 commit(s).`, the command to undo it, and the build command.

3. Build llama.cpp as usual, for example for Vulkan:

   ```bash
   cmake -B build -DGGML_VULKAN=ON && cmake --build build -j
   ```

   For CUDA: `-DGGML_CUDA=ON` instead.

### When llama.cpp has moved on

Update and apply again on a fresh branch:

```bash
git switch master && git pull
../patches/ggml-org/llama.cpp/apply.sh --branch patched vulkan-iq-mmvq
```

`--branch patched` resets the branch `patched` to the newest master first, so no old commits stay on it. A patch that
is already on the branch is skipped. When a patch was updated here and an older version of it is on your branch,
`apply.sh` says so and shows the command for a fresh branch.

### When a patch does not apply

llama.cpp changes every day, and sometimes a patch no longer fits. `apply.sh` then stops and leaves your checkout as
it was. It prints the llama.cpp commit the patches were last tested on ([BASE](BASE)), and how to use them there.
The daily check opens an issue here when that happens, and a refreshed patch follows.

### Undo

`apply.sh` prints the command, for example `git reset --hard 5c28615b8`. Or go back to master: `git switch master`.

## Where the numbers come from

Every number above was measured on our own machines, with the patched and the unpatched llama.cpp built from the same
commit and run one after the other. Each patch's page gives the machine, the model, the commands and the limits.
Each patch was built, checked against llama.cpp's own tests or a perplexity run, and measured before it went in.

## For maintainers

- `series` is the order in which patches apply; each folder's `META` gives its summary, status, what it needs, and
  (`formerly`) earlier titles of its commits, so `apply.sh` recognises an older version on a reader's branch. A patch
  counts as applied when `git patch-id` of each of its files matches a commit on the branch.
- `tools/refresh.sh LLAMA_DIR` carries every patch to llama.cpp's newest master and writes the patch files and `BASE`
  again. On a conflict it stops in a temporary worktree; fix it there, `git am --continue`, then
  `tools/refresh.sh --in WORKTREE`.
- The check ([.github/workflows/llama.cpp.yml](../../.github/workflows/llama.cpp.yml)) applies each patch alone and all together,
  builds for the CPU and Vulkan, runs llama.cpp's tests on a software Vulkan driver, and builds for CUDA once a week.
  The software driver does not use the integer-dot kernels of `vulkan-iq-mmvq`; those are checked on real cards
  (each patch's page says how).

## License

MIT, as llama.cpp. The patches change llama.cpp, which is MIT-licensed by the ggml authors.
