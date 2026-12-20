# musubi-tuner patches

**What you get:** LoRA training in musubi-tuner that uses your second graphics card, NVIDIA or AMD Radeon.
- **Both cards train together, an NVIDIA card and an AMD card in one job (0002).** An RTX 3060 and a Radeon RX 6800 XT
  trained a Wan LoRA 1.76 times as fast as the RTX 3060 alone, with the same weights on both cards.
- **A second card holds the part of a model that does not fit (0001).** It replaces the system RAM musubi-tuner
  normally uses for this. In a machine with 8 GB of RAM, an RTX 3060 trains a Wan 14B LoRA with a spare Radeon RX 6800
  XT holding the model; musubi-tuner as released cannot even load the model there. With RAM to spare, a second NVIDIA
  card is as fast as musubi-tuner's fastest RAM mode, and the training needs 4 GB of RAM instead of 20.

**For:** [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) LoRA training (LoRA, LoHa, LoKr) on an NVIDIA card,
with a second NVIDIA card or an AMD Radeon card.

**Needs:**
- musubi-tuner installed as a git checkout.
- Training on an NVIDIA and an AMD card together: [VRAMShare](https://github.com/Cinderella-Man/vramshare)'s library
  for PyTorch across both vendors
  ([docs/amd.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md#pytorch-and-vllm-across-both-cards)),
  Docker and AMD's ROCm PyTorch image. An AMD card that computes fp16 fast (Radeon RX 6000 or newer).
- An AMD card holding a model: VRAMShare's AMD module and park tool
  ([docs/amd.md](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md#park-a-models-weights-on-the-amd-card)).
- Two NVIDIA cards work with any driver. They are fast when they can copy straight from card to card: with CUDA P2P,
  or with [VRAMShare's CUDA layer](https://github.com/Cinderella-Man/vramshare/blob/main/docs/cuda-layer.md) for two
  generations of cards, GeForce cards on NVIDIA's stock driver, and any two cards in a PC with an Intel Core CPU.

**Tested on:** musubi-tuner `f8a1b03` ([BASE](BASE)), its newest commit on `main` on 2026-12-12.

| Patch | What it does for you | Status |
|---|---|---|
| `0001-Block-swap-keep-the-swapped-blocks-on-another-graphi...` | `--block_swap_holder cuda:1` or `amd`: the swapped blocks live on that card instead of in RAM, and the model loads without passing through RAM. `--block_swap_holder_ram_blocks` keeps some of them in RAM as well | experimental |
| `0002-Multi-card-training-an-accumulation-count-per-card-d...` | `--ddp_rank_accumulation 7,6`: in one job across cards of different speed, the faster card computes more images per update, so neither waits for the other; the update is still the mean over all images | experimental |

## Measured

### RTX 3060 12 GB + Radeon RX 6800 XT 16 GB: one training job on both cards (0002)

A Wan 2.1 T2V 1.3B LoRA (rank 32, fp16, 480x272 images, gradient checkpointing). The RTX 3060 ran musubi-tuner with a
CUDA PyTorch, the RX 6800 XT with AMD's ROCm PyTorch image. VRAMShare's library joined them into one job (PyTorch's
DDP). The 3060 sits on CPU lanes, the RX 6800 XT behind the chipset, both PCIe 3.0 x4; the machine has 8 GB of RAM.

| | Images per second | vs the RTX 3060 alone |
|---|---|---|
| RTX 3060 alone | 2.41 | 1.00x |
| RX 6800 XT alone (fp16) | 2.02 | 0.84x |
| both, the same number of images per update on each (6 + 6) | 4.00 | 1.66x |
| **both, 7 images per update on the RTX 3060 and 6 on the RX 6800 XT (`--ddp_rank_accumulation 7,6`)** | **4.23** | **1.76x** |

- That is 95 % of the two cards' speeds added together.
- Both cards ended every run with exactly the same LoRA weights, checked bit for bit.
- Exchanging the gradients after every image instead (1 + 1) gave 1.17x; after 4 on each card, 1.60x.
- The RX 6800 XT trains at 84 % of the RTX 3060's speed in fp16. In bf16 it was 2.5 times slower than in fp16: RX 6000
  cards have no fast bf16. The Wan trainer takes its precision from the model file, so use an fp16 file
  ([Use it](#train-on-an-nvidia-and-an-amd-card-together-0002)).
- The two cards' data went through system RAM; VRAMShare's direct route between the cards was not loaded.
- Not measured: a larger dataset than 16 images, other models, an RTX 3060 without our test machine's 100 W power cap (it would be
  faster alone, so the gain would be smaller).

### The model on a second card (0001)

The model is Wan 2.1 T2V 14B (fp8, 14.3 GB). Each run trains a rank-32 LoRA on 480x272 images, with gradient
checkpointing. Times are seconds per training step, from step 10 to step 30.

#### RTX 3060 12 GB + Radeon RX 6800 XT 16 GB, 8 GB of RAM

The model fits neither the 3060 nor the RAM. The 3060 sits on CPU lanes (PCIe 3.0 x4), the RX 6800 XT behind the
chipset (PCIe 3.0 x4).

| Swapped blocks kept in | Seconds per step |
|---|---|
| RAM (musubi-tuner as released, either block swap mode) | does not load |
| **the RX 6800 XT, written into the 3060 by the Radeon, 22 of 40 blocks swapped** | **4.65** |
| the RX 6800 XT, written by the Radeon, 24 of 40 swapped | 5.10 |
| an RTX 3090 on NVIDIA's stock driver (`cuda:1`) | 10.30 |
| the RX 6800 XT, read by the 3060 (`VRAMSHARE_PARK_PUSH=0`) | 17.30 |

- Each step moves the swapped blocks in twice: once forward and once backward.
- The Radeon's link behind the chipset, about 3 GB/s, sets the pace.
- The training used 3.5 GB of RAM.
- Keeping 4 blocks in pinned RAM as well gave 4.80 s, but left 189 MB of RAM free. That is not worth it on 8 GB.
- When the Radeon writes the blocks, it needs VRAMShare's `nvidia-drm` option. Without it the 3060 reads them, which
  is 3.7 times slower across a chipset.
- The RTX 3090 could not copy straight to the 3060 on the stock driver, so NVIDIA's driver staged its copies through
  RAM. With an RTX 3090 in the machine you would rather train on the 3090 itself.
- The loss after 30 steps was the same with every holder.

#### Three RTX 3090s, two on PCIe 4.0 x8, one behind the chipset at x4, 121 GB of RAM

| Swapped blocks kept in (20 of 40 swapped) | Seconds per step | RAM used |
|---|---|---|
| RAM, musubi-tuner's default | 4.65 | 14.7 GB |
| RAM, pinned (`--use_pinned_memory_for_block_swap`) | 2.35 | 21.4 GB |
| RAM, `--block_swap_h2d_only` | 2.50 | 16.8 GB |
| RAM, `--block_swap_h2d_only` + pinned | 1.50 | 19.8 GB |
| **the second RTX 3090 (`--block_swap_h2d_only --block_swap_holder cuda:1`)** | **1.50** | **4.0 GB** |
| the same, RAM limited to 8 GB | 1.55 | 4.0 GB |
| RAM limited to 8 GB, musubi-tuner's own modes | does not load | |
| the RTX 3090 behind the chipset | 2.15 | 4.0 GB |
| the same, with 12 of the 20 blocks in pinned RAM (`--block_swap_holder_ram_blocks 12`) | 1.50 | 10.0 GB |
| no block swap (needs 18.7 GB on the card) | 1.35 | 3.9 GB |

- The second card holds the blocks at the same 1.50 s through VRAMShare's CUDA layer too. That was measured on the
  P2P driver, with the layer carrying every copy.
- The step takes 1.50 s against 1.35 s without block swap. The copies during the forward pass fill the card's x8
  link, and pinned RAM hits the same limit.
- On these cards a second card replaces 16 GB of RAM. It does not make the training faster than RAM can.

## Use it

```bash
cd musubi-tuner
git am /path/to/patches/kohya-ss/musubi-tuner/patches/*.patch
```

Expected: `git log --oneline -2` shows `Block swap: keep the swapped blocks on another graphics card` and `Multi-card
training: an accumulation count per card`. A training run with `--block_swap_holder` prints `LoRAStreamOffloader[...]:
H2D-only block swap. ... masters on cuda:1.` (or `masters on AMD Radeon ..., pushed by it.`). Nothing changes until you
set an option. 0001 alone works too.

| Setting | What it does |
|---|---|
| `--block_swap_holder cuda:1` | with `--blocks_to_swap N --block_swap_h2d_only --gradient_checkpointing`: the swapped blocks live on CUDA device 1. Put the training card first in `CUDA_VISIBLE_DEVICES` |
| `--block_swap_holder amd` | the swapped blocks live on the first AMD card (`amd:1` the second). Needs VRAMShare's park tool on `PYTHONPATH` and `amdgpu_nv_peer` loaded |
| `VRAMSHARE_PARK_PUSH=0` | the NVIDIA card reads the blocks instead of the AMD card writing them (slower across a chipset) |
| `--block_swap_holder_ram_blocks K` | K of the swapped blocks stay in pinned RAM and are copied at the same time as the holder's. Use it with `--block_swap_ring_size 3`, for a holder on a slower link than RAM |
| `--ddp_rank_accumulation 7,6` | in a job across several cards: each card's number of images per update, rank 0 first ([below](#train-on-an-nvidia-and-an-amd-card-together-0002)) |

The 3060 + RX 6800 XT run above, with musubi-tuner's [Wan](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md)
latents and text encoder outputs cached first:

```bash
PYTHONPATH=~/vramshare/tools/amd/park CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  python src/musubi_tuner/wan_train_network.py --task t2v-14B \
  --dit wan2.1_t2v_14B_fp8_e4m3fn.safetensors --fp8_base --dataset_config dataset.toml --sdpa \
  --mixed_precision bf16 --gradient_checkpointing --optimizer_type adamw --learning_rate 2e-4 \
  --network_module networks.lora_wan --network_dim 32 --timestep_sampling shift --discrete_flow_shift 3.0 \
  --blocks_to_swap 22 --block_swap_h2d_only --block_swap_holder amd \
  --max_train_epochs 16 --output_dir out --output_name my-lora
```

With two NVIDIA cards: `CUDA_VISIBLE_DEVICES=0,1` and `--block_swap_holder cuda:1`, the training card first.

### Train on an NVIDIA and an AMD card together (0002)

Each card runs its own copy of musubi-tuner: the NVIDIA card with your CUDA PyTorch, the AMD card in AMD's ROCm
PyTorch image. VRAMShare's `run-pair.sh` starts both and joins them through its library.

1. Build VRAMShare's library for both cards: [docs/amd.md, step 1](https://github.com/Cinderella-Man/vramshare/blob/main/docs/amd.md#pytorch-and-vllm-step-1).
   Its step 2 checks that the two cards work together.
2. Put everything the AMD card needs in one work folder: the musubi-tuner checkout with these patches, the model file,
   the dataset with its cached latents and text encoder outputs, and the output folder. The AMD container sees only
   that folder (`MODELS` below).
3. Install musubi-tuner's other packages for the AMD card, next to the image's own PyTorch:

   ```bash
   W=~/musubi-pair
   docker run --rm -v $W:$W -w $W rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 bash -c \
     "pip install -q virtualenv && python3 -m virtualenv -q --system-site-packages amd-venv && amd-venv/bin/pip install -q \
      accelerate==1.15.0 diffusers==0.40.0 transformers==5.17.0 safetensors==0.8.0 einops==0.7.0 av==17.1.0 \
      opencv-python-headless==4.10.0.84 ftfy==6.3.1 easydict==1.13 sentencepiece toml==0.10.2 voluptuous==0.15.2 \
      huggingface-hub==1.32.0"
   ```

   Expected: `$W/amd-venv/lib/python3.12/site-packages` holds those packages, and no second PyTorch.
4. RX 6000 cards: train in fp16. The Wan trainer takes the precision from the model file, so convert a bf16 file once:

   ```bash
   python -c "from safetensors.torch import load_file, save_file; import torch; \
   sd = load_file('wan2.1_t2v_1.3B_bf16.safetensors'); \
   save_file({k: v.half() if v.dtype == torch.bfloat16 else v for k, v in sd.items()}, 'wan2.1_t2v_1.3B_fp16.safetensors')"
   ```

5. Time a few steps on each card alone, then give each card a share of the images in the ratio of their speeds: the
   RTX 3060 took 0.41 s an image, the RX 6800 XT 0.50, so 7 and 6.
6. Train, from VRAMShare's `tools/amd/nccl-bridge` folder. The NVIDIA card is rank 0, so its count comes first.
   `musubi_pair.py` is in this folder of the patches repository:

   ```bash
   MODELS=$W CUDA_PY=~/venv-cuda/bin/python CUDA_VISIBLE_DEVICES=0 examples/run-pair.sh \
     ~/patches/kohya-ss/musubi-tuner/musubi_pair.py --amd-site $W/amd-venv/lib/python3.12/site-packages \
     $W/musubi-tuner/src/musubi_tuner/wan_train_network.py --task t2v-1.3B --dit $W/wan2.1_t2v_1.3B_fp16.safetensors \
     --mixed_precision fp16 --dataset_config $W/dataset.toml --sdpa --gradient_checkpointing \
     --optimizer_type adamw --learning_rate 2e-4 --network_module networks.lora_wan --network_dim 32 \
     --timestep_sampling shift --discrete_flow_shift 3.0 --max_data_loader_n_workers 0 \
     --ddp_rank_accumulation 7,6 --max_train_steps 2000 --save_every_n_steps 200 --output_dir $W/out --output_name my-lora
   ```

   Expected: lines from both cards (`[nvidia]`, `[amd]`), each saying `communicator rank ... with a amd card` (or `with a
   nvidia card`), a step counter on the NVIDIA side, and at the end `exit: nvidia rank 0, amd rank 0`.

- `--ddp_rank_accumulation` trains as one pass that cycles through the dataset until `--max_train_steps`, so save with
  `--save_every_n_steps`; epoch-based saving and sampling do not apply.
- Each update covers all images of both cards (13 with 7,6). That is a larger batch than usual; adjust the learning
  rate or the counts as you would for a larger batch.
- `--max_data_loader_n_workers 0` keeps the RAM down: each card's training took about 2 GB of RAM.
- Without `--ddp_rank_accumulation` the two cards also train as one job, with the same number of images each; the
  faster card then waits for the slower one (6 + 6: 1.66x above).

To undo: `git reset --hard f8a1b03`. That drops the patch together with any other commit of yours in that folder.

**Not tested:**
- Models other than Wan 2.1 14B (0001) and Wan 2.1 1.3B (0002). Wan 2.2, HunyuanVideo, FramePack, FLUX.1 Kontext, FLUX.2, Qwen-Image and Z-Image
  training share this block swap, so the option reaches them, untested.
- Video datasets.
- Inference scripts: they use musubi-tuner's classic block swap.
- Full fine-tuning: a holder keeps read-only copies, so it needs frozen weights.
- Windows.
- Cards other than the RTX 3090, RTX 3060 and RX 6800 XT.
