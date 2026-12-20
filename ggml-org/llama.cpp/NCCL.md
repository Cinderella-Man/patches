# llama.cpp with NCCL, ready to run

**What you get:** llama.cpp for Linux that splits each layer across two or three NVIDIA cards (`-sm tensor`) with
NVIDIA's NCCL library, without building anything. llama.cpp's own Linux downloads are built without NCCL. With them a
tensor split falls back to llama.cpp's internal all-reduce, and prompts run much slower. RTX 3060 + GTX 1070 Ti,
Qwen3.8-27B: prompts 260 → 381 tokens per second, generation 21.0 → 22.6.

**Who it is for:** you have two or more NVIDIA cards on Linux (x64) and run llama.cpp, or want to.

**What you need first:** NVIDIA's driver, 575 or newer (a GTX 10 card's newest is 580). Nothing else: each download
carries NCCL, the CUDA runtime and cuBLAS.

## 1. Download

The downloads are on [this repository's releases page](https://github.com/Cinderella-Man/patches/releases), named
`llama.cpp-<commit>-nccl-ubuntu-cuda-12.9-x64.tar.gz`. One download covers the same cards as llama.cpp's own: GTX 900
and newer, Tesla P40, P100 and V100, RTX 20 to RTX 50.

It comes twice: llama.cpp as it is, and `-patched` with every patch of this folder (for example
[cuda-allreduce-lanes](patches/cuda-allreduce-lanes): prompts at NCCL's speed and generation at llama.cpp's own
all-reduce speed, together). Both are built from the llama.cpp commit in the name, the one the patches are tested on.

```bash
tar -xzf llama.cpp-*-nccl-ubuntu-cuda-12.9-x64.tar.gz
cd llama.cpp-*-nccl-ubuntu-cuda-12.9-x64
./llama-server --list-devices
```

Expected: one `CUDA` line per card.

On GTX 900 and GTX 10 cards, the Tesla V100, RTX 20 cards and the A100, the first start translates llama.cpp's
programs for the card, as with llama.cpp's own download. It happens once (on a GTX 1070 Ti the first start took 55 s,
the next 9 s); CUDA keeps the result, given room:

```bash
export CUDA_CACHE_MAXSIZE=4294967296
```

## 2. Run with the tensor split

```bash
./llama-server -m model.gguf -ngl 99 -sm tensor
```

To check that NCCL carries the exchange, start it once with `NCCL_DEBUG=INFO` and look for its route:

```bash
NCCL_DEBUG=INFO ./llama-server -m model.gguf -ngl 99 -sm tensor 2>&1 | grep -m3 -o -E 'NCCL version [^ ]*|via [A-Z0-9/a-z]+'
```

Expected: `NCCL version 2.x` and `via P2P/...` (cards that have CUDA P2P) or `via SHM/...` (through system RAM).
If llama.cpp instead prints `NCCL not compiled in`, the build you started is not this one.

## Faster still

- GeForce cards on NVIDIA's stock driver, two generations of cards (a Tesla V100 beside a GeForce, for example) and
  any two cards in a PC with an Intel Core CPU exchange through system RAM (`via SHM`). [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md)
  lets NCCL go card to card instead (`via P2P/CUMEM`): on the RTX 3060 + GTX 1070 Ti, prompts 427 tokens per second,
  generation 23.4.
- GeForce cards that can get CUDA P2P with the
  [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) exchange card to card on their own.

## Measured

RTX 3060 12 GB (PCIe 4.0 x16) + GTX 1070 Ti 8 GB (PCIe 3.0 x4, a chipset slot), NVIDIA's driver 580, llama.cpp
`0528f5a21`, Qwen3.8-27B UD-IQ4_XS, `llama-bench -sm tensor -ts 3/2 -b 2048 -ub 2048`, tokens per second:

| | prompt (pp2048) | generation (tg128) |
|---|---|---|
| without NCCL (as llama.cpp's own Linux downloads) | 260 | 21.0 |
| **with NCCL** | **381** | **22.6** |
| with NCCL through VRAMShare's CUDA layer | 427 | 23.4 |
| for comparison: layer split (`-sm layer -ts 2/1`) | 421 | 17.1 |

## Limits

- Experimental: measured on one pair of cards. Two cards of very different speed are not the tensor split's best
  case; with the layer split, see [sched-offload-peer](patches/sched-offload-peer).
- About 1 GB to download: llama.cpp's own Linux download plus its separate CUDA runtime download, and NCCL (400 MB).
- Linux x64 only. The downloads follow llama.cpp's commit in their name, not its daily master.
- Built with [tools/build-nccl.sh](tools/build-nccl.sh) in NVIDIA's CUDA image: `tools/build-nccl.sh out` builds the
  same download (`--patched` for the second one).
