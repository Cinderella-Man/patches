# patches

**What you get:** changes to open-source projects you build yourself (faster, or working where the project's own
release does not), kept as plain `git` patch files that you apply to the project's newest code.

Each project has a folder named after its repository on GitHub (`owner/project`). Each folder has its own `apply.sh`,
its list of patches, the upstream commit they were last tested on (`BASE`), and a page that says what every patch does
for you, how it was measured, and how to apply it.

| Project | What you get | Folder |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Up to 25 % faster generation for i-quant models on Vulkan, faster prompts when one model is split across two or more cards, a slower second card that speeds up generation without slowing prompts | [ggml-org/llama.cpp](ggml-org/llama.cpp) [![check](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml/badge.svg)](https://github.com/Cinderella-Man/patches/actions/workflows/llama.cpp.yml) |
| ROCm ([runtime](https://github.com/ROCm/rocm-systems), [rocBLAS](https://github.com/ROCm/rocm-libraries)), [PyTorch](https://github.com/ROCm/pytorch), [Triton](https://github.com/triton-lang/triton), [vLLM](https://github.com/vllm-project/vllm) | ROCm, PyTorch and vLLM on Radeon RX 470/480/570/580/590 (gfx803), which AMD's own builds no longer support. Experimental: from the community's gfx803 work, reviewed and rebuilt; each folder has a `next/` set for the newest releases. One command builds the Docker image from them: [tools/gfx803-build](tools/gfx803-build) | [ROCm/rocm-systems](ROCm/rocm-systems), [ROCm/rocm-libraries](ROCm/rocm-libraries), [ROCm/pytorch](ROCm/pytorch), [triton-lang/triton](triton-lang/triton), [vllm-project/vllm](vllm-project/vllm) [![check](https://github.com/Cinderella-Man/patches/actions/workflows/gfx803.yml/badge.svg)](https://github.com/Cinderella-Man/patches/actions/workflows/gfx803.yml) |
| [vLLM](https://github.com/vllm-project/vllm) | vLLM 0.35 on a Radeon RX 6800, 6800 XT or 6900 XT (gfx1030), which AMD's vLLM image leaves out, alone or beside an NVIDIA card (tensor and pipeline parallel). With PyTorch's TunableOp about as fast as llama.cpp on these cards. One command builds the Docker image: [tools/vllm-rocm-build](tools/vllm-rocm-build) | [vllm-project/vllm](vllm-project/vllm/README.md#other-amd-chips-vllm-035-on-an-rx-6000-gfx1030) |
| [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) (ComfyUI's video upscaler) | Faster when the model does not fit your card: BlockSwap copies ahead and loads the model while the frames encode, the VAE shares its tiles with your other NVIDIA cards (720p 44 → 31 s, 1080p 95 → 61 s on three RTX 3090s), and a 12 GB RTX 3060 with 8 GB of RAM runs the 7B model at the card's own speed, from the NVMe or a spare AMD card. The same output, bit for bit | [numz/ComfyUI-SeedVR2_VideoUpscaler](numz/ComfyUI-SeedVR2_VideoUpscaler) |
| [Strata](https://github.com/Niko1221/Strata) (Qwen3.8-Flash-Next on several NVIDIA cards) | The all-cards split engine runs Unsloth's smaller Qwen3.8-Flash-Next quants (UD-Q2_0 to UD-IQ4_XS), reads prompts 31-45 % faster through NCCL, and generates about 7 % faster where the cards have P2P: on three RTX 3090s about 3,600 prompt tokens/s and 200-290 generated. On two cards of different sizes it shares each layer by memory and lets each card keep its own experts: an RTX 3090 + RTX 3060 read 8K prompts 1.8x faster | [Niko1221/Strata](Niko1221/Strata) |
| [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) (LoRA training for Wan, HunyuanVideo, FLUX, Qwen-Image and more) | An NVIDIA card and an AMD Radeon card train one LoRA together: an RTX 3060 and a Radeon RX 6800 XT 1.76x as fast as the RTX 3060 alone, the same weights on both cards. And block swap with a second graphics card holding the model instead of system RAM: a Wan 14B LoRA on an RTX 3060 in a machine with 8 GB of RAM, a spare Radeon holding the model (4.65 s per step, where musubi-tuner as released cannot load it) | [kohya-ss/musubi-tuner](kohya-ss/musubi-tuner) |

Everything is on `main`: patches for different releases live side by side in their folders (`patches/` for the pinned
release, `next/` for the newer one), each described in its folder's page.

A check per project runs against that project's newest code; its badge is green when every patch still applies (and,
where the folder says so, builds and passes the project's own tests).

Cloned this when it was `llama.cpp-patches`? `git pull` still works, and the old `./apply.sh` forwards to
`ggml-org/llama.cpp/apply.sh`.

## License

Each folder's patches are under the license of the project they change (llama.cpp: MIT; ROCm: the license of the
subproject each patch changes, MIT for CLR, HIP, rocBLAS and Tensile, University of Illinois/NCSA for ROCR-Runtime;
PyTorch: BSD-3-Clause; Triton: MIT; vLLM: Apache-2.0; SeedVR2: Apache-2.0; musubi-tuner: Apache-2.0; Strata: MIT). The repository's own scripts
and pages are MIT ([LICENSE](LICENSE)).
