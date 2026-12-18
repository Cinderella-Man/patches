# vulkan-gp100-no-intdot: a Tesla P100 on Vulkan without the slow integer path

**What you get:** llama.cpp on Vulkan reads prompts on a Tesla P100 12 times faster: 504 tokens per second instead of
40 on an 8B model, with generation slightly faster too (50 instead of 48). No setting is needed, and other cards in
the same machine keep their own fast path.

**For:** a Tesla P100 (12 GB or 16 GB, PCIe or SXM2) or a Quadro GP100, run with llama.cpp's Vulkan backend: alone, or
beside another card that CUDA cannot pair with it (an Intel Arc or an AMD Radeon card, with `-dev Vulkan0,Vulkan1`).

**Needs:** nothing else.

## Measured

A Tesla P100 16 GB (NVIDIA's driver 580) beside an Arc B580 12 GB, PCIe 3.0 x8 each, Qwen3-8B Q4_K_M, `llama-bench
-p 512 -n 128`, tokens per second:

| | Tesla P100: prompt / generation | Arc B580: prompt / generation |
|---|---|---|
| llama.cpp as it is | 40.2 / 48.3 | 2,159 / 67.6 |
| llama.cpp with `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` (the only way around it so far) | 503.7 / 50.5 | 2,161 / **54.9** |
| **this patch** | **503.0 / 50.5** | **2,172 / 67.5** |

The setting that worked before switches the integer path off for every card in the process, and the Arc B580 then
generates 19 % slower. With the patch only the P100 leaves it.

For comparison, the same P100 on CUDA: 693 / 42.2. On Vulkan with this patch it generates faster than on CUDA.

Checked again on llama.cpp `e1c548b6b` with every patch of this repository: the P100 listed with `int dot: 0`,
480.9 / 51.2; the Arc B580 `int dot: 1`, 2,180 / 69.2.

A 27B model (Qwen3.8-27B Q4_K_S) split by tensors across the Arc B580 and the Tesla P100 (`-sm tensor`) answered a
3,700-token chat word for word the same with the patch as with the setting.

## Use it

Apply and build with `-DGGML_VULKAN=ON`. `llama-bench --list-devices` shows the P100's line with `int dot: 0`.

## Limits

- Measured on one Tesla P100. The Quadro GP100 and the other Tesla P100 models are the same chip (device IDs 0x15f0,
  0x15f7, 0x15f8, 0x15f9) but were not tested.
- Maxwell cards (GTX 900, Tesla M40, M60) lack the same instruction; they are not on the list, untested.

## What it changes

NVIDIA's driver reports the packed 8-bit dot product as hardware-accelerated on GP100 (sm_60), which has no such
instruction: it came with sm_61, the rest of the GTX 10 line and the Tesla P40. llama.cpp keeps a list of devices
whose integer dot product it does not use (`ggml_vk_integer_dot_broken`); the patch adds GP100's device IDs to it, for
NVIDIA's driver and for Mesa's NVK.
