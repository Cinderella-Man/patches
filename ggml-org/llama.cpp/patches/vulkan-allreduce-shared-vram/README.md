# vulkan-allreduce-shared-vram: tensor parallel on Vulkan without the trip through system RAM

**What you get:** with `-sm tensor` on Vulkan, the cards add up their results in each other's video memory instead of
going through system RAM. On an RTX 3080 + Radeon RX 6800 XT, against llama.cpp master: prompts 14-22 % faster,
generation 2-4 %. On a Tesla V100 + RTX 3090, prompts 18 % faster.

**For:** two or more cards in one model with `-sm tensor` on Vulkan, which CUDA cannot pair: different generations,
an NVIDIA card with an AMD card, or an NVIDIA card with an Intel Arc card (Arc B580 + Tesla P100: prompts 2.7 times
faster than through system RAM).

**Needs:** the cards must be able to read each other's video memory. On NVIDIA that takes VRAMShare's `nvidia-drm`
option, and with an AMD card its `amdgpu_nv_peer` module:
[VRAMShare](https://github.com/Cinderella-Man/vramshare) has the steps. Check:
`cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints `Y`. Without it the patch says so and adds up
through system RAM as usual. With an Intel Arc card, VRAMShare's `xe_nv_peer` lets the NVIDIA card use the Arc
card's memory; without it the patch works one way (below).

## Measured

RTX 3080 12 GB + Radeon RX 6800 XT 16 GB (PCIe 3.0 x4 each), llama.cpp `64aa64d1d` (2026-12-10, with llama.cpp's own
fix for tensor parallel on AMD cards, [PR #34027](https://github.com/ggml-org/llama.cpp/pull/34027)) built with and
without this patch, measured in one session. Yi-1.5-6B f16, `-sm tensor -ts 1,1`, tokens/s:

| | `llama-bench` prompt (512) / generation | `llama-server`, a 3,013-token chat prompt: reading / generating |
|---|---|---|
| stock | 1,402 / 49.0 | 1,361 / 47.5 |
| this patch, switch off | 1,386 / 48.9 | |
| **this patch, `GGML_VK_ALLREDUCE_P2P=1`** | **1,701 / 50.1** | **1,606-1,639 / 48.0-49.0** |

`llama-server` answered with the same texts either way (temperature 0). Qwen3.8-27B UD-IQ4_XS on the same pair (a second session), `-ts
3,4`, 32K context, `llama-batched-bench`, reading / generating after a prompt of:

| | 4,096 tokens | 16,384 | 32,512 |
|---|---|---|---|
| stock | 490 / 30.6 | 453 / 29.6 | 407 / 28.5 |
| **this patch** | **575 / 31.5** | **524 / 30.8** | **462 / 29.7** |

`llama-bench -p 512 -n 128 -r 5`, the same 27B: stock 496 / 31.3, this patch **588 / 32.5**; UD-Q5_K_S 454 / 27.8 and
**519 / 28.8**. `llama-server`, Yi-1.5-6B, a 3,013-token prompt, in a second session: stock 1,316-1,364 / 46.5-46.6,
this patch 1,593-1,632 / 48.1-48.2.

Perplexity of the 27B (4 chunks of 512 tokens, `-b 512`): 5.7450 through the shared memory, 5.7450 through llama.cpp's
own path.

### Arc B580 + Tesla P100

Arc B580 12 GB + Tesla P100 16 GB (PCIe 3.0 x8 each, an AMD Ryzen 5 5500; NVIDIA's driver 580 with VRAMShare's
`nvidia-drm` option), llama.cpp `e0c489147` with this patch and [vulkan-gp100-no-intdot](../vulkan-gp100-no-intdot)
(without it, `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`). Qwen3.8-27B Q4_K_S (14.5 GiB, more than either card holds),
`-sm tensor`, `llama-bench -p 512,2048 -n 128 -b 2048 -ub 2048 -r 5`, tokens/s:

| | prompt (512) | prompt (2,048) | generation |
|---|---|---|---|
| through system RAM (this patch, switch off) | 74.7 | 76.0 | 18.1 |
| this patch, one way (the Arc card writes into the P100; the P100's results are read from the P100's memory) | 200.1 | 205.8 | 18.0 |
| **this patch, both ways** (VRAMShare's `xe_nv_peer` loaded) | **207.3** | **215.2** | 18.0 |

`llama-server`, q8_0 context cache, a 3,704-token chat prompt with a 200-token answer: 77 tokens/s reading and 60 s
in all through system RAM; **188 tokens/s and 32 s** with this patch, both ways (184 and 33 s one way). The answers
were word for word the same in all three; perplexity (4 x 512) 3.5528 in all three. For comparison, the Tesla P100
alone (the rest of the model in system RAM) took 60 s, and generates 14.3 tokens/s.

Checked again on llama.cpp `e1c548b6b` with every patch of this repository, `-ts 3/2`: one way 200.6 / 199.9 / 18.6,
both ways 208.9 / 208.7 / 18.6; perplexity 3.5427 through system RAM, one way and both ways.

### Earlier measurements (llama.cpp before 2026-12-10)

Tesla V100 (PCIe 3.0 x4) + RTX 3090 (PCIe 4.0 x16), driver 580.178.04, Qwen3.8-27B Q8_0, `-sm tensor`:

| tokens/s | prompt (2048) | generation |
|---|---|---|
| through system RAM (stock) | 347 | 27.9 |
| **through the shared memory** | **412** | **28.9** |

RTX 3080 12 GB + Radeon RX 470 4 GB, Qwen3.8-27B UD-IQ4_XS (13.4 GiB, more than the RTX 3080 holds), `-sm tensor
-ts 10,3`, q8_0 context cache, prompt / generation in tokens/s:

| | short | after 16,384 tokens | after 32,512 tokens |
|---|---|---|---|
| through system RAM (stock) | 180 / 24.8 | 155 / 7.4 | 146 / 7.4 |
| **through the shared memory** | 177 / 24.8 | 146 / **22.6** | 137 / **21.8** |

Perplexity was identical to the stock path on both pairs.

**The RX 470 rows compare with stock's tensor split before llama.cpp's own fix (PR #34027, or the earlier
[vulkan-allreduce-host-shrink](../vulkan-allreduce-host-shrink)).** Stock's fall to 7.4 tokens/s after a long prompt has
the shape of that bug: generation fell after the first long prompt and stayed flat. On the RX 6800 XT pair the bug
alone made the same fall (49 → 17.7), and stock with the fix generated as fast as this patch (43.6 against 43.5 after
32,512 tokens). The RX 470 pair has not been measured again with the fix, so most of its 7 → 22 is likely that bug, not
this patch.

RTX 3080 12 GB + Radeon RX 6800 XT 16 GB, Yi-1.5-6B f16, `-sm tensor -ts 1,1`, llama.cpp `aace1f594`, both with
vulkan-allreduce-host-shrink, `llama-server` chat requests, tokens/s:

| | short prompt: generating | 3,013-token prompt: reading / generating |
|---|---|---|
| through system RAM (stock + the fix) | 48.6-49.3 | 1,345-1,367 / 46.1-47.4 |
| **through the shared memory** | **49.7-50.4** | **1,612-1,641** / **48.2-48.3** |

Qwen3.8-27B UD-IQ4_XS on the same pair, `-ts 3,4`, 32K context, after 32,512 tokens (`llama-batched-bench`), reading /
generating: stock + vulkan-allreduce-host-shrink 411 / 28.6, through the shared memory 461 / 28.9.

On llama.cpp `5c28615b8` with this collection applied (RTX 3080 + RX 470, Qwen3.8-27B UD-IQ3_XXS, `-ts 10/3`),
generation after an 8,192-token prompt: 7.4 tokens/s through system RAM, **24.2** through the shared memory (against
stock before the fix, as above).

## Use it

```bash
GGML_VK_ALLREDUCE_P2P=1 build/bin/llama-server -m model.gguf -ngl 99 -sm tensor -dev Vulkan1,Vulkan0 -ts 10,3
```

`-dev` lists the faster card first; `build/bin/llama-bench --list-devices` shows the names on your machine. `-ts` sets
each card's share: give the card with less memory less.

For generation, also try `GGML_VK_ALLREDUCE_SPIN_US=2000` (llama.cpp's own setting, default 200: how long a thread
waits actively for the other card before it sleeps). On the Arc B580 + Tesla P100 the 27B generated 18.9 tokens/s
instead of 17.9 with it, prompts unchanged; it keeps one CPU thread busy while the model runs.

## Check it

Expected in the log: `ggml_vulkan: all-reduce writes straight into peer VRAM (dma-buf P2P)`. `llama-server`,
`llama-batched-bench` and `llama-bench` print it only with `-v`. Other lines:

- `P2P all-reduce needs nvidia-drm with peer_vidmem_dmabuf=1 (VRAMShare), using host memory`: VRAMShare's
  `nvidia-drm` is not loaded (a reboot brings NVIDIA's own back unless VRAMShare's boot install is in place).
- `P2P all-reduce buffers failed, using host memory` (NVIDIA cards only), `P2P all-reduce buffers failed, using
  generic all-reduce` (with an AMD card): the cards cannot read each other's memory yet; check the driver steps.
- `peer dma-buf not importable`, then `device 1 cannot import device 0's VRAM, so 0 reads 1's partials from 1's VRAM`
  and `(one-way imports ...)`: one card cannot use the other's memory (an NVIDIA card beside an Intel Arc card without
  `xe_nv_peer`). The patch then works one way: still card to card, a few percent slower than both ways.

`GGML_VK_ALLREDUCE_P2P=force` skips the `nvidia-drm` check (for a driver that shares video memory some other way).
Without VRAMShare's `nvidia-drm`, an AMD card then stops at the first token: `radv/amdgpu: Not enough memory for
command submission.`, then `device lost on Vulkan0`.

## Limits

- Four pairs tested. On the RX 6800 XT pair the gain is mostly prompts (+14-22 %); generation gains 2-4 %. On the
  RX 470 pair prompts gained nothing or lost a little.
- `llama-perplexity` at its default 2,048-token batches lost the AMD card on the RTX 3080 + RX 6800 XT (`nvidia-drm`
  logs `Failed to map NvKmsKapiMemory`, then `radv/amdgpu: Not enough memory for command submission.` and `device
  lost`); with `-b 512` it runs. The version before 2026-12-10 does the same, so it is not new; the cause is still
  open. `llama-server`, `llama-bench` and `llama-batched-bench` (prompts up to 32,512 tokens) ran without it.
- On CUDA-capable pairs, CUDA with NCCL is faster than any Vulkan path.

## What it changes

Each card's receive buffer lives in its own video memory, is shared as a dma-buf, and the other cards write straight
into it. The buffers are rounded up to 64 KiB, the size NVIDIA's driver needs to import memory from an AMD card. When an
NVIDIA card takes part, it first checks that VRAMShare's `nvidia-drm` option is on. When one card can import the
other's buffer and not the other way round, that direction is read instead of written: the sender leaves its result
in its own buffer and the receiver reads it from there. Four commits; builds on llama.cpp's Vulkan all-reduce.
