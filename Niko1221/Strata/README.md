# Strata patches

**What you get:** Qwen3.8-Flash-Next on two or more NVIDIA cards with Strata's all-cards split engine (every card
computes a share of every layer, so all of them work on every token), faster and with more models:

- **Unsloth's smaller quants run on it at all.** Strata v0.2.30's split engine refuses Unsloth's UD-IQ4_XS, UD-Q3_K_XL,
  UD-Q2_K_XL, UD-IQ2_XS and UD-Q2_0 files ("does not read this model's routed experts"); with 0008 and 0010 they load,
  and 0009 keeps UD-Q2_0's 2-bit experts at 2.5 bits instead of 4.5 (about 8 GB less VRAM).
- **ukisai's Swift-1.5 fine-tune runs on it too** (0013): its quants carry Q2_K, Q3_K, IQ2_XS and Q4_1 experts, K-quant
  and i-quant dense tensors and Q4_0 / Q4_1 / Q5_0 / Q5_1 per-layer tables, which the engine did not read.
- **bartowski's quants run on it too** (0015): llama.cpp's quantizer gives some layers' up experts another type than their
  gate (Q4_K_M: Q6_K up beside Q4_K gate) and keeps the model's MTP layer in the file; the engine refused both. Now such a
  layer runs its gate and up as two launches into the same buffer, Q6_K experts are read, and the MTP layer is skipped.
- **Faster on three power-capped RTX 3090s** (0016-0018, 0020, 0021 and 0023, on by default): the decode MoE kernels decode each
  i-quant weight block once for all of a job's rows, with a cheaper sign step and two weight rows a warp, and the pushed window
  sums and attention merge carry half the bytes (decode rounds 4-9 % shorter in all), timestamps on the prompt sums' stream make
  8K-32K prompts 3-4 % faster (all of these: the same tokens), and the prompt attention's partials cross the cards in fp16
  (+3.4-3.9 %, one more fp16 rounding). 0018 also adds `FNX_PF_TRACE`, a per-pass trace of the prompt's exchanges, and 0022
  `FNX_ROUND_DETAIL`.
- **Two cards of different sizes** (0024, 0025): each card gets a share of every layer by its memory
  (`FNX_FF_SPLIT=mem`) and keeps as many experts in VRAM as it has room for, instead of only what the smallest card
  holds. An RTX 3090 + RTX 3060 with GSQ-RCO IQ3_S (47 GiB of experts, most of them in RAM): 8K prompts 1.8x faster (714
  to 1,287 tokens/s) and decode rounds 31 % shorter (44 % at `FNX_FF_SPLIT=14,6`), the same tokens; a model far bigger
  than the cards no longer stops at the start with `expert cache: slots: out of memory`. On that pair Strata's own engine
  on the RTX 3090 alone was still faster through Strata's app (see Measured), so try your pair both ways.
- **Models bigger than your RAM's share for experts run at all** (0014, opt-in): Swift-1.5 Q4_K_M (75 GiB of experts)
  went from 2 to 244 / 1,362 / 2,361 prompt tokens/s at 1K / 8K / 32K on three RTX 3090s and 121 GiB of RAM.
- **A model too big for your RAM no longer freezes the machine** (0011, 0012): the engine keeps a page-locked copy of
  every routed expert in RAM; on Linux, running out of RAM that can be page-locked stalls the whole machine. Now the
  start stops with a line saying how much it needed, and the per-layer table is locked only in the RAM the experts
  leave.
- **Prompts read 25-45 % faster** when the cards exchange their partial sums through NCCL (0001) instead of Strata's own
  exchange through system RAM: on three RTX 3090s an 8K prompt reads at about 3,500 tokens/s instead of 2,450.
- **Generation about 7 % faster** when your driver lets the cards write into each other's memory (CUDA P2P): 0003 pushes
  the decode sums straight into the other cards (the same answers, token for token).

**For:** [Strata](https://github.com/Niko1221/Strata) on Linux with two or more NVIDIA cards of one architecture (identical
ones, or with 0024 and 0025 cards of different memory sizes),
running Qwen3.8-Flash-Next with the all-cards split engine (`strata-split-N`), the whole model in the cards' memory or
nearly so.

**Needs:**
- Strata built from source (a git checkout, the CUDA toolkit 13.x, CMake and Ninja). Strata's packaged binaries do not
  carry these patches.
- 0001: an NCCL library (`libnccl.so.2`) on the library path: [NVIDIA's NCCL](https://github.com/NVIDIA/nccl), or the
  [VRAMShare fork](https://github.com/Cinderella-Man/nccl-vramshare), which was about 10 % faster again here.
- 0003: a driver that allows CUDA P2P between your cards (NVLink, workstation cards, or a P2P-enabled driver for
  GeForce cards such as [this guide's](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)). Without
  it the engine says so in one line and keeps its usual exchange; nothing breaks.
- 0024's uneven splits: a build with `FF_MAX` (448 for two cards, see below); without it the even split is the only one.

**Tested on:** Strata `v0.2.30` ([BASE](BASE)), its newest release on 2026-12-12, on three RTX 3090s; 0024 and 0025 on an
RTX 3090 + RTX 3060 (Intel Core i9-10900KF, PCIe 3.0 x8 each) only.

| Patch | What it does for you | Status |
|---|---|---|
| `0001-split-cuda-FNX_PF_NCCL-1-sums-the-prompt-chunks-...` | `FNX_PF_NCCL=1`: the prompt's partial sums go through NCCL (pull request Niko1221/Strata#7380) | stable |
| `0002-tests-split-the-no-peer-call-checks-...` | Strata's own tests know the NCCL path | stable |
| `0003-split-cuda-DSTRATA_SPLIT_CUDA_PEER-ON-builds-...` | a build with `PEER=1` pushes the decode sums into the other cards' memory over P2P, after a start check of every pair (pull request Niko1221/Strata#7554) | stable |
| `0004-split-cuda-the-HOSTRING-start-line-...` | the start line says when the push is on | stable |
| `0005-split-cuda-the-peer-probe-waits-...` | the start check no longer fails by chance (one start in five on some machines) | stable |
| `0006-terminal-the-conversation-cache-budget-...` | Strata's server sizes its conversation cache right for models in several files (Niko1221/Strata#7579) | stable |
| `0007-generate-the-prompt-chunk-RAM-guard-...` | Ubuntu's 7.0 kernels: Strata no longer counts 17 GiB of RAM it cannot pin (Niko1221/Strata#7589) | stable |
| `0008-split-read-Unsloth-s-UD-IQ4_XS-...` | the split engine reads Unsloth's Q5_0 and IQ2_XXS experts: UD-IQ4_XS, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XS and UD-Q2_0 load | new |
| `0009-split-keep-Strata-s-Q2_0-routed-experts-...` | Strata's own 2-bit experts (in UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS) stay at 2.5 bits a value in VRAM instead of 4.5 | new |
| `0010-split-up-to-16-expert-sizes-...` | the expert cache takes up to 16 expert sizes (Unsloth's UD-Q2_K_XL mixes more than the four it had room for) | new |
| `0011-split-stop-before-a-page-locked-allocation-...` | every page-locked allocation first checks the RAM that can still be locked (MemAvailable less every CMA page) and stops the start with a clear line instead of freezing Linux; `FNX_LOCK_RESERVE_MIB`, `FNX_LOCK_CHECK=0` | new |
| `0012-split-lock-the-PLE-and-token-tables-after-...` | the per-layer and token tables are locked after the experts' page-locked copy is made, in the RAM it leaves (CMA pages left out) | new |
| `0013-split-read-ukisai-s-Swift-1.5-GGUFs-...` | ukisai's Swift-1.5 quants load: IQ2_XS, Q2_K, Q3_K and Q4_1 experts (decode dots and prompt tiles), K-quant / i-quant dense tensors, Q4_0 / Q4_1 / Q5_0 / Q5_1 per-layer tables | new |
| `0014-split-FNX_EXPERT_HOST_TRIM-1-gives-back-...` | `FNX_EXPERT_HOST_TRIM=1`: the pools' hottest experts are pinned on the cards, and once the engine is up their RAM copies are given back and the per-layer table is locked in that RAM (CMA pages counted as room for that late lock); for models whose experts and table do not both fit in lockable RAM | new, opt-in |
| `0015-split-read-bartowski-s-quants-...` | bartowski's GGUFs load: gate and up experts of two types in one layer (two launches, one buffer; every other layer runs as before), Q6_K experts (decode dot and prompt tile), an MTP layer kept in the file (`block_count` = 48 + 1) left unread | new |
| `0016-split-the-decode-MoE-kernels-decode-an-i-quant-...` | IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS experts: a decode job's rows share one decoding of each weight block (ggml's dots split in two, the same bits) | new |
| `0017-split-the-pushed-window-sum-with-plain-fp16-pairs-...` | with the CUDA peer push, a decode window's sum sends 4-byte fp16 pairs and one flag per block instead of tagged 8-byte words: half the bytes, the same sums (`FNX_RING_FLAG=0` for the old words) | new |
| `0018-split-timestamps-on-the-prompt-sums-stream-...` | `FNX_PF_RING_MARK` (default 2): timing events on the prompt sums' stream around each sum, +3-4 % on 8K-32K prompts with NCCL, the same tokens; `FNX_PF_TRACE=1/2`: the sums' and the stream's times per pass | new |
| `0019-split-FNX_FF_SPLIT-...` | `FNX_FF_SPLIT=a,b,c`: the cards' FF slices in 32-value blocks (a tool; the even split stayed fastest on three RTX 3090s) | new, opt-in |
| `0020-split-the-prompt-attention-s-partials-cross-the-...` | the prompt attention's partials cross the cards as fp16 outputs (520 instead of 1,032 bytes a row and head): with one card on PCIe 4.0 x4, 8K-64K prompts +3.4-3.9 %; at most one more fp16 rounding of the attention output, the same tokens in 4 of 5 requests (`FNX_PF_ATT_F16=0` for the fp32 partials); `FNX_PF_TRACE` also times the attention exchange | new |
| `0021-split-the-i-quant-decode-dots-sign-step-...` | the i-quant decode dots put the grid values' signs on in 5 integer instructions instead of the emulated `__vcmpne4` / `__vsub4` (the same integers: every grid byte is non-zero), and windows of 2+ rows run a gate\|up kernel taking two weight rows a warp: the kernel +14-33 % at 4-8 rows on an RTX 3090, decode +1.8-2.2 % on GSQ-RCO IQ3_S and +0.3-1.3 % on UD-IQ3_XXS, the same bits (`FNX_GU_TWO=0` for the one-row kernel) | new |
| `0022-split-sfnx-FNX_ROUND_DETAIL-1-...` | `FNX_ROUND_DETAIL=1`: the server logs per request where a decode round went (verify window, drafter, commit, the session's own) | new, opt-in |
| `0023-split-the-decode-attention-merge-with-plain-...` | the decode attention merge sends plain fp32 values and one flag per block instead of tagged 8-byte words: half the bytes, the same bits; decode +0.5-1.5 % with one card on PCIe 4.0 x4 (`FNX_ATT_FLAG=0` for the tagged words) | new |
| `0024-split-FNX_FF_SPLIT-mem-shares-the-FF-width-...` | `FNX_FF_SPLIT=mem`: the cards' FF slices in proportion to their memory (13,7 for 24 + 12 GB); a build with `FF_MAX=448` lets one of two cards take more than half (the kernels' buffers were sized for the even slice) | new, opt-in |
| `0025-split-each-card-keeps-as-many-experts-in-VRAM-...` | each card keeps as many experts in VRAM as it has room for, so a bigger card no longer keeps only what the smallest holds (`FNX_EXPERT_PER_CARD=0`: one set for all cards, as before); an expert cache too big for a card puts more of the coldest experts in RAM instead of stopping the start | new |

## Measured

Three RTX 3090s (two on PCIe 4.0 x8 CPU lanes, one at x4 behind the X570 chipset, 250 W each), Ryzen 9 5900X, 121 GB
of RAM, Ubuntu 26.04 with a P2P-enabled driver, Strata v0.2.30 with these patches (`strata-split-3`), Unsloth's v3.1
GGUF files of Qwen3.8-Flash-Next, DFlash2 drafting, 256K context, greedy decoding of real text. Tokens per second; the
engine's own timings, the same prompts for every row.

| Unsloth quant (file size) | Needs | Prompt at 1K / 8K / 32K / 128K | Generation after it |
|---|---|---|---|
| UD-Q2_0 (70.5 GB) | 0008, 0009 | 2,268 / 3,642 / 3,589 / 3,410 | 276 / 234 / 196 / 173 |
| UD-IQ2_XS (75.8 GB) | 0008 | 2,265 / 3,625 / 3,638 / 3,445 | 208 / 222 / 183 / 159 |
| UD-Q2_K_XL (79.6 GB) | 0008, 0010 | 2,212 / 3,222 / 3,504 / 3,370 | 254 / 243 / 180 / 172 |
| UD-IQ3_XXS (83.6 GB) | (loads without them) | 2,263 / 3,613 / 3,628 / 3,446 | 294 / 199 / 193 / 164 |
| UD-Q3_K_XL (89.5 GB) | 0008 | 1,392 / 3,460 / 3,484 / 3,320 | 221 / 189 / 175 / 163 |
| UD-IQ4_XS (93.7 GB) | 0008 | 797 / 3,276 / 3,345 / 3,215 | 202 / 176 / 179 / 160 |
| UD-Q4_K_XL (111.3 GB) | 0012, 0014 (`FNX_EXPERT_HOST_TRIM=1`) | 327 / 2,528 / 2,510 / - | 154 / 126 / 123 / - |

ukisai's Swift-1.5 fine-tune, the same setup (0013; 1K / 8K / 32K):

| Swift-1.5 quant (file size) | Prompt at 1K / 8K / 32K | Generation after it |
|---|---|---|
| IQ2_XXS (75.2 GB) | 2,262 / 3,514 / 3,654 | 260 / 254 / 166 |
| Q2_K (80.9 GB) | 1,980 / 3,539 / 3,672 | 226 / 250 / 189 |
| Q3_K_M (92.0 GB) | 536 / 2,930 / 3,276 | 189 / 186 / 150 |
| IQ4_XS (97.7 GB) | 591 / 3,067 / 3,113 | 176 / 187 / 174 |
| Q4_K_M (119.6 GB), `FNX_EXPERT_HOST_TRIM=1` | 244 / 1,362 / 2,361 | 143 / 117 / 125 |

Every Swift-1.5 quant from IQ2_XXS to Q5_K_M runs this way on three RTX 3090s and 121 GiB of RAM; through the server's
API (1K / 8K / 32K-token prompts) from 1,808 / 3,340 / 3,578 prompt and ~190-225 decode tokens/s for IQ2_XXS down to
138 / 1,118 / 1,735 and ~95 for Q5_K_M, whose experts are 85.5 GiB. Q5_K_L (the same experts and a 50.7 GiB Q8_0 table)
runs too (124 / 1,021 / 1,728, ~95 decode) but peaks at 116 GiB of memory there; Q6_K (101.4 GiB of experts) cannot be
page-locked at all.

bartowski's quants of Agnes 3.0 Qwen (a Flash Next fine-tune), the same setup with 0015, through the server's API (the model's
template adds a ~240-token system prompt, so the requests are 1.3K / 8.4K / 33K tokens; decode at 8K / 32K):

| Agnes 3.0 quant (file size, layers with gate and up of two types) | Prompt at 1K / 8K / 32K | Generation at 8K / 32K |
|---|---|---|
| IQ2_M (86.0 GB, 13) | 1,931 / 3,229 / 3,516 | 210 / 175 |
| IQ3_XXS (93.2 GB, 16) | 546 / 2,576 / 3,238 | 196 / 183 |
| Q3_K_M (97.6 GB, 16) | 342 / 2,477 / 2,997 | 204 / 153 |
| Q4_K_M (127.1 GB, 15), `FNX_EXPERT_HOST_TRIM=1 FNX_EXPERT_RAM_GIB=6` | 146 / 1,241 / 1,794 | 99 / 90 |

UD-Q3_K_XL and UD-IQ4_XS do not fit the three cards beside a 256K K/V pool: the engine keeps 4.5 and 8.6 GiB of their
experts in RAM, which costs short prompts (the experts are copied in every prompt pass). Generation speed moves with how
many drafted tokens the text accepts, so compare rows of one quant.

What each part adds, UD-IQ3_XXS, prompt tokens per second at 8K / 32K and generation at 8K:

| Setup | Prompt | Generation |
|---|---|---|
| Strata v0.2.30 as released (its own exchange through system RAM) | 2,443 / 2,461 | 198 |
| 0001 with NVIDIA's NCCL 2.32.7 (through system RAM) | 3,189 / 3,231 (+31 %) | 189 |
| 0001 with the VRAMShare NCCL fork | 3,532 / 3,555 (+45 %) | 196 |
| the same without the peer push (0003, `FNX_PEER=0`) | 3,542 / 3,563 | 183 (-6.5 %) |
| plus every expert in the cards' memory (`FNX_EXPERT_RAM_GIB=0`) | 3,600 / 3,621; 1K prompts 2,245 instead of 1,663 | 201 |

**Two cards of different sizes** (0024, 0025): an RTX 3090 + RTX 3060 (24 + 12 GB, PCIe 3.0 x8 each), Intel Core
i9-10900KF (no P2P between its slots), 123 GiB of RAM, GSQ-RCO IQ3_S (84 GB, 47 GiB of routed experts), DFlash2, 8K
real-text prompts, NVIDIA's NCCL 2.32.7 (`FNX_PF_NCCL=1`, through system RAM on this CPU), `FNX_EXPERT_RAM_GIB` unset with
0025. Prompt tokens/s, then decode ms a round (shorter is faster):

| Split | Before 0025 (one set of experts for both cards) | With 0025 |
|---|---|---|
| even (as released) | 714, 103.5 ms | 732, 103.6 ms |
| `FNX_FF_SPLIT=mem` (13,7) | 541, 94.8 ms | 1,287, 71.0 ms |
| `FNX_FF_SPLIT=12,8` | - | 1,388, 73.2 ms |
| `FNX_FF_SPLIT=14,6` | 583, 74.7 ms | 1,029, 57.5 ms |

12,8 reads prompts fastest, 14,6 (about the two cards' memory bandwidth, 936 : 360 GB/s) decodes fastest, `mem` sits
between; at each split the tokens are the same with and without 0025. The VRAMShare NCCL fork was 6-8 % slower than
NVIDIA's NCCL here: the links stream experts during every prompt pass. Through Strata's own app the same engine read
these prompts at 818-1,012 tokens/s and generated 36-65; Strata's own engine on the RTX 3090 alone, the RTX 3060 idle, read
them at 1,407-1,424 and generated 63-92, faster on this pair.

What did not help on these cards: two cards instead of three (UD-Q2_0: prompts 7-17 % and generation 11-16 % slower),
Strata's MTP draft layer instead of DFlash2 (prompts 35 % slower), `--spec 4` / `--spec 8`, `--lookup 0`, larger
prompt chunks. **The split engine needs RAM for every expert**: with its expert cache (the default) it keeps a
page-locked copy of every routed expert in RAM beside the per-layer table, whatever the cards hold. On a 121 GiB machine
whose kernel keeps 17.4 GiB that page-locked memory cannot use (Ubuntu's 7.0 kernels: Kexec HandOver's scratch), UD-Q4_K_XL
(71.7 GiB of experts) froze the machine before 0011 and 0012; with them it starts (the table partly locked). Bigger ones
(Swift-1.5 Q4_K_M, 75 GiB of experts and a 33 GiB table) then read their table from the disk and crawl (2 prompt tokens
a second) unless `FNX_EXPERT_HOST_TRIM=1` (0014) gives most expert copies back once the engine is up.

## Apply and build

```bash
git clone https://github.com/Niko1221/Strata && cd Strata && git switch -c patched v0.2.30
/path/to/patches/Niko1221/Strata/apply.sh
SRC=$PWD B=$PWD/build-split CUDA=/usr/local/cuda ARCH=86 CARDS="2 3" PEER=1 bash tools/packaging/build_split_cuda.sh
```

`ARCH` is your cards' compute capability (86 for RTX 30, 89 for RTX 40, 120 for RTX 50), `CARDS` the card counts to
build, `PEER=1` the peer push (leave it out without a P2P driver). The script prints the engine's path:
`build-split/src/split/strata-split-3` for three cards. Start it with `bash`: the tag keeps it without the executable
bit ("Permission denied" otherwise). For cards of different memory sizes add `FF_MAX=448` (two cards): the widest FF
slice one card may take, so that `FNX_FF_SPLIT` can give the bigger card more than half.

## Run

Strata's own launcher starts the split engine by itself only in the cases it knows (two RTX A6000 or RTX PRO 6000 cards).
For other cards give Strata's server a run config that names the engine, as Strata's launcher writes one for a split run
(`terminal/strata_control/split_engine.py`, `split_config`): `"exe"` the patched `strata-split-N`, `"args"` with
`--native <the model's first .gguf>`, `"drafting"` and `"split_engine_note"`, and in `"env"`:

| Setting | What it does |
|---|---|
| `FNX_PF_NCCL=1` | the prompt sums through NCCL (0001); put the folder of `libnccl.so.2` in the config's `"lib_dirs"` |
| `FNX_EXPERT_RAM_GIB=0` | every expert in the cards' memory when the model fits: short prompts read up to a third faster; very long prompts (255K) about 7 % slower. Leave it out for a model that does not fit: each card keeps the coldest experts in RAM by itself, as many as it lacks room for (0025) |
| `FNX_FF_SPLIT=mem` | cards of different memory sizes (0024, a build with `FF_MAX`): each card's share of every layer by its memory. `12,8` or `14,6` (32-value blocks in CUDA's card order; Strata's server orders the cards as nvidia-smi does) favour prompts or generation |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` and a card order with the card on the slowest slot last | a card behind the chipset (PCIe x4) slows the others least as the last card |

The engine's own log says which exchange it runs: `fnx: The prompt sums use NCCL (libnccl.so.2).` and
`fnx: Peer push between the cards is on (...)`, or one line saying why not.
