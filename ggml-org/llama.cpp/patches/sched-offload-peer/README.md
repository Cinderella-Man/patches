# sched-offload-peer: a second card for generation, without slower prompts (experimental)

**What you get:** when a model doesn't fit your main card and a second, slower card holds the rest, prompts no longer
slow down. The fast card does the prompt work for the second card's layers too, while generation keeps the second
card's speed advantage. RTX 3080 + Radeon RX 470: prompts 197 → 859 tokens per second with generation unchanged at
24.6, and 1,089 with 4,096-token batches. That beats the RTX 3080 alone at both: at its best it gets 882 prompt / 7.9
generation (set up for prompts, as llama-server can run it) or 433 / 10.9 (set up for generation). Two NVIDIA cards,
an RTX 3060 and a GTX 1070 Ti: prompts 354 → 447 tokens per second at 15.6 generation, where the RTX 3060 alone gets
490 / 6.0 ([below](#two-nvidia-cards-rtx-3060--gtx-1070-ti)).

**For:** layer split (the default `-sm layer`) across a fast card and a slower one that holds the layers that don't
fit the fast card. Mixed vendors work (CUDA + Vulkan), and so do two NVIDIA cards on CUDA. Any model; measured on
Qwen3.8-27B.

**Needs:** [llama-outputs-cap](../llama-outputs-cap), which `apply.sh` adds (it changes nothing until you set
`LLAMA_N_OUTPUTS_MAX`; `llama-bench` needs it at 4,096-token batches, `llama-server` doesn't). Off until you set
`GGML_SCHED_OFFLOAD_PEER=1`. Prompt batches of 2,048 tokens or more (`-b 2048 -ub 2048`).

Why this helps: generation reads every weight once per token, so each card reading its own layers from its own memory
is fastest, and a spare card's memory beats system RAM by far (the RX 470 at ~211 GB/s against dual-channel DDR4's
~43). Prompts are the opposite: they're compute work, where an old card is slow. llama.cpp already moves prompt work
for layers in system RAM to the GPU ("op offload": the weights are copied over once per batch). This patch does the
same for a slower card's layers.

## Measured

RTX 3080 12 GB (PCIe 3.0 x4 chipset slot) + Radeon RX 470 4 GB, Ryzen 9 3900X, 8 GB of DDR4. Qwen3.8-27B UD-IQ4_XS
(13.4 GiB, more than the RTX 3080 holds), CUDA + Vulkan, `-dev CUDA0,Vulkan0 -ts 4,1`, `llama-bench`, tokens/s:

| | prompt, 2,048-token batches | prompt, 512-token batches | generation |
|---|---|---|---|
| RTX 3080 alone, 55 layers (the rest on the CPU), set up for generation | out of memory at this batch size | 433 | 10.9 |
| RTX 3080 alone, 44 layers, set up for prompts (llama.cpp `5c28615b8`) | 625 | | 6.6 |
| RTX 3080 alone, 52 layers, set up for prompts (as llama-server runs it; llama-bench too from llama.cpp `866dc60a3`) | 789-794 | | 9.4 |
| both cards | 197 | 203 | 24.6 |
| **both cards, `GGML_SCHED_OFFLOAD_PEER=1`** | **859** | 361 | **24.3-24.7** |

With 4,096-token batches (`LLAMA_N_OUTPUTS_MAX=64 -b 4096 -ub 4096`), a 4,096-token prompt:

| | prompt | generation |
|---|---|---|
| RTX 3080 alone, 48 layers (more don't fit) | 882 | 7.9 |
| **both cards, with the patch** | **1,089** | **24.7** |

After a 30,720-token conversation, a 2,048-token prompt (q8_0 context cache, flash attention):

| | prompt | generation |
|---|---|---|
| RTX 3080 alone, 50 layers, 512-token batches (after 32,512 tokens) | 319 | 4.4 |
| both cards | 106 | 17.7 |
| **both cards, with the patch** | **661** | **20.1** |

Quality: perplexity in 2,048-token chunks (79 chunks) 4.2714 with the patch, 4.2713 without (± 0.032), and the patch
computes it more than twice as fast. With a q8_0 context cache: 4.3779 with, 4.3771 without (20 chunks, ± 0.067).

### Two NVIDIA cards: RTX 3060 + GTX 1070 Ti

RTX 3060 12 GB (PCIe 4.0 x16, a CPU slot) + GTX 1070 Ti 8 GB (PCIe 3.0 x4, a chipset slot), NVIDIA's driver 580, the
same model (more than the RTX 3060 holds), CUDA on both cards (`-dev CUDA0,CUDA1`, llama.cpp `0528f5a21`). llama-server
with a q8_0 context cache, a 3,352-token prompt, tokens/s:

| | prompt | generation |
|---|---|---|
| RTX 3060 alone (llama-server's own fit, 2,048-token batches) | 490 | 6.0 |
| both cards, `-ts 3,2 -c 12288 -b 4096 -ub 4096` | 354 | 15.6 |
| **both cards, the same, `GGML_SCHED_OFFLOAD_PEER=1`** | **447** | **15.6** |
| both cards, `-ts 2,1 -c 16384 -b 2048 -ub 2048` | 385 | 16.1 |
| both cards, the same, `GGML_SCHED_OFFLOAD_PEER=1` | 386 | 16.1 |

- The GTX 1070 Ti makes answers 2.6 times as fast as the RTX 3060 alone. With the patch, prompts are back at 91 % of
  the RTX 3060 alone's.
- It pays with 4,096-token batches and a large share of the model on the older card. With 2,048-token batches and a
  third of the model there, llama-server gains nothing; `llama-bench`'s full 2,048-token batches gain 5 % (421 → 443),
  and 31 % at `-ts 3/2` with 4,096-token batches (382 → 501).
- The older card needs no room for prompt work with the patch: at `-ts 3,2` with 2,048-token batches the GTX 1070 Ti
  runs out of memory without it, and runs with it (414 tokens/s in `llama-bench`).
- The gain is smaller than with the RX 470 for two reasons. llama.cpp's quantized prompt math runs on the GTX 1070
  Ti's integer units, so it is not that slow at prompts. And its weights cross its PCIe 3.0 x4 slot, about 2.8 GB/s,
  for every batch.
- Answers were word for word the same with and without. Perplexity (20 chunks of 2,048): 4.3766 without, 4.3771 with
  (± 0.067).
- A GTX 10 card needs CUDA 12 to build (CUDA 13 dropped those cards). On Ubuntu 26.04, CUDA 12.9 needs gcc 13
  (`-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13`). Its `crt/math_functions.h` also clashes with the system's C library
  (`exception specification is incompatible` for `cospi`, `sinpi`, `rsqrt`): adding `noexcept (true)` to those six
  declarations in that header fixes it.

## Use it

```bash
GGML_SCHED_OFFLOAD_PEER=1 build/bin/llama-server -m model.gguf -ngl 99 \
  -dev CUDA0,Vulkan0 -ts 4,1 -b 2048 -ub 2048 -c 32768 -ctk q8_0 -ctv q8_0 -np 1
```

With a shorter context (12K) there is room for 4,096-token batches:

```bash
GGML_SCHED_OFFLOAD_PEER=1 build/bin/llama-server -m model.gguf -ngl 99 \
  -dev CUDA0,Vulkan0 -ts 4,1 -b 4096 -ub 4096 -c 12288 -ctk q8_0 -ctv q8_0 -np 1
```

Two NVIDIA cards, the newer one first:

```bash
GGML_SCHED_OFFLOAD_PEER=1 build/bin/llama-server -m model.gguf -ngl 99 \
  -dev CUDA0,CUDA1 -ts 3,2 -b 4096 -ub 4096 -c 12288 -ctk q8_0 -ctv q8_0 -np 1
```

- `-dev` names the fast card first. `build/bin/llama-server --list-devices` shows the names on your machine.
- `-ts` splits the layers. Give the slower card what doesn't fit the fast one, and leave the fast card about 1 GB free
  for its working memory. A shorter context leaves room for more layers on the fast card, which speeds up both:
  `-c 16384 -ts 54,11` read a 3,352-token prompt at 739 and answered at 25.0, `-c 12288 -ts 55,10` at 778 and 26.0
  (one layer more stopped at the first long prompt).
- Keep `-ngl 99` and `-ts`: without them llama.cpp's automatic fit keeps a margin on each card and puts part of the
  model on the CPU (answers at 10 tokens/s instead of 24 here).
- `-np 1`: one chat at a time. llama-server's default of several needs more working memory than the 12 GB card had
  left (`cudaMalloc failed: out of memory` at start).
- `-b 2048 -ub 2048`: the weights are copied once per batch, so bigger batches pay most. At 512-token batches prompts
  still gain (203 → 361), but the RTX 3080 alone set up for prompts is faster there.
- With a 32K context the 12 GB card had no room for 4,096-token batches. To measure them with `llama-bench`, set
  `LLAMA_N_OUTPUTS_MAX=64` (llama-outputs-cap): `llama-bench` otherwise sets aside 4 GB for results on the slower card,
  which `llama-server` doesn't.

Measured with llama-server, one chat, a 3,366-token prompt: the first line read it at 672 tokens per second (stock
llama.cpp: 205) and answered at 23.7; the second at 909. With `-c 16384` the second line loaded but ran out of CUDA's
scratch memory on the first long prompt in a fresh build (that memory is not part of llama.cpp's plan): if that happens,
use a smaller `-c` or `-ub`. Short messages (80 tokens) and generation run as fast as
stock llama.cpp (86-100 and 24.1-24.2 tokens per second): batches under 256 tokens stay on the slower card, where they
are quicker than copying its weights over (`GGML_SCHED_OFFLOAD_PEER_MIN_BATCH` changes that limit). The RTX 3080
alone with 4,096-token batches (46 layers, a 16K context): 625-719 and 6.3-6.5. A prompt a little longer than a batch reads
slower per token, because its last, partial batch pays the whole copy.

Checked as a reader would (fresh clones of llama.cpp master `aa16847d7` and this repository, `apply.sh`, CUDA + Vulkan
build), with the previous version of the patch: llama-bench 725 / 24.7, and the first line above worked as written.

## Limits

- Experimental: one machine, one model family.
- Only for a second card much slower than the first. With a fast one it costs prompt speed: RTX 3080 + Radeon RX
  6800 XT (llama.cpp `64aa64d1d`, Qwen3.8-27B UD-IQ4_XS, CUDA + Vulkan, `-ts 4,1`, 2,048-token batches), prompts
  1,096 tokens per second without the switch and 827 with it, generation 39.7 either way, perplexity the same (4.4296
  / 4.4302). Copying the RX 6800 XT's layers to the RTX 3080 takes longer than letting the RX 6800 XT compute them.
- The weights of the slower card's layers are copied through system RAM for every prompt batch (about 2.7 GB per
  batch here), through two pinned buffers so the read and the write overlap. The fast card's slot sets the speed
  (here PCIe 3.0 x4); a faster slot shortens it. `GGML_SCHED_OFFLOAD_PEER_GENERIC_COPY=1` uses llama.cpp's own copy
  (slower; for comparison). Between two NVIDIA cards llama.cpp's own copy between the cards runs instead (CUDA takes it
  through system RAM unless the cards have CUDA P2P).
- Pipeline parallelism is off while the variable is set (prompts run on one card, so it has nothing to overlap).
- If you applied an earlier version of this patch, `apply.sh` says so and skips it: apply on a fresh branch from
  master (`apply.sh --branch patched ...`) to get this one.

## What it changes

`ggml-backend.cpp`: the scheduler's op offload also takes weights on a lower-priority card, for graphs whose matmuls
are large enough to offload (prompt batches). The output layer stays put, each copied input is kept once, and a write
into the slower card's own cache doesn't pull the next ops back to it (in those graphs only). Batches under 256 tokens
are not offloaded. `src/llama-context.cpp`: llama.cpp doesn't pin a
layer's norms to the slower card for batches of 32+ tokens. `src/llama-graph.cpp`: a recurrent layer's convolution
state is gathered on the fast card before it is written into the slower card's cache (otherwise llama.cpp copies the
whole 84 MB input it is cut from, per layer). The copy of the slower card's weights goes through two pinned host
buffers, queued on the fast card's stream; between two cards of one kind (two NVIDIA cards) the backend's own copy
runs, once. `ggml-cuda.cu`: with the variable set, CUDA accepts an op whose weight sits on another NVIDIA card (the
scheduler copies it in); without this, a second NVIDIA card's work never moved. One commit.
