#!/usr/bin/env bash
# For maintainers: build "llama.cpp with NCCL, ready to run" (NCCL.md) in NVIDIA's CUDA devel image, which has NCCL.
#
#   tools/build-nccl.sh OUT_DIR [--patched] [--cuda 12.9.2] [--archs '<CMAKE_CUDA_ARCHITECTURES>']
#
# llama.cpp at this folder's BASE, as it is or with every patch (--patched), built with llama.cpp's own release flags
# (its release.yml, ubuntu-cuda) but -DGGML_CUDA_NCCL=ON, and llama.cpp's default set of card generations unless
# --archs. The archive carries NCCL, the CUDA runtime and cuBLAS (found through $ORIGIN), so it needs only NVIDIA's
# driver. Needs docker; pulls nvidia/cuda:<cuda>-devel-ubuntu24.04 if missing. Writes OUT_DIR/<name>.tar.gz; the
# source and build stay in OUT_DIR/src-<plain|patched>, so a second run only builds what changed.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
die() { echo "build-nccl.sh: $*" >&2; exit 1; }
out=${1:?usage: tools/build-nccl.sh OUT_DIR [--patched] [--cuda VERSION] [--archs LIST]}; shift
patched=0 cuda=12.9.2 archs=
while [ $# -gt 0 ]; do
  case $1 in
    --patched) patched=1 ;;
    --cuda) cuda=${2:?}; shift ;;
    --archs) archs=${2:?}; shift ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
mkdir -p "$out"; out=$(cd "$out" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
src="$out/src-$([ $patched = 1 ] && echo patched || echo plain)"; mkdir -p "$src"
cp -r "$here/patches" "$here/apply.sh" "$here/series" "$here/BASE" "$work/"

cat > "$work/inside.sh" <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends git build-essential cmake ninja-build libssl-dev ca-certificates > /dev/null
[ -e /usr/lib/x86_64-linux-gnu/libnccl.so.2 ] || apt-get install -y -qq --no-install-recommends libnccl2 libnccl-dev > /dev/null
git config --global --add safe.directory '*'
[ -d /src/.git ] || git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp /src
git -C /src fetch -q origin master
git -C /src checkout -q --detach "$(cat /p/BASE)"
git -C /src reset -q --hard "$(cat /p/BASE)"
[ "$PATCHED" = 0 ] || GIT_COMMITTER_NAME=build GIT_COMMITTER_EMAIL=build@localhost /p/apply.sh -C /src --all
cd /src
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DLLAMA_BUILD_TESTS=OFF ${ARCHS:+-DCMAKE_CUDA_ARCHITECTURES=$ARCHS} ${CCCL:+-DGGML_CUDA_CCCL_VERSION=$CCCL} | tee /tmp/cmake.log
# CMake prints "Found NCCL" at the first configure only; in a build folder kept from an earlier run the build rules
# say it: CMake adds GGML_USE_NCCL only when it found NCCL this time
grep -q -- '-DGGML_USE_NCCL' build/build.ninja || { echo "NCCL not found: not building without it" >&2; exit 1; }
cmake --build build -j "$(nproc)"
GENS=${ARCHS:-the default set of llama.cpp}
major=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
nccl=$(sed -n 's/^#define NCCL_VERSION_CODE \([0-9]*\)/\1/p' /usr/include/nccl.h)
base=$(git rev-parse --short=9 "$(cat /p/BASE)")  # llama.cpp's commit, not the one the patches make
name="llama.cpp-$base$([ "$PATCHED" = 1 ] && echo -patched || true)-nccl-ubuntu-cuda-$CUDA_SHORT-x64"
cd build/bin
ldd libggml-cuda.so | grep -q libnccl.so.2 || { echo "libggml-cuda.so does not use NCCL" >&2; exit 1; }
cp -L /usr/lib/x86_64-linux-gnu/libnccl.so.2 /usr/local/cuda/lib64/libcudart.so.$major \
      /usr/local/cuda/lib64/libcublas.so.$major /usr/local/cuda/lib64/libcublasLt.so.$major .
cp ../../LICENSE LICENSE-llama.cpp
cp /usr/share/doc/libnccl2/copyright LICENSE-NCCL 2>/dev/null || true
{
  echo "llama.cpp $base (ggml-org/llama.cpp)$([ "$PATCHED" = 1 ] && echo ", with every patch of github.com/Cinderella-Man/patches/tree/main/ggml-org/llama.cpp" || true)"
  echo "built with NCCL $nccl and CUDA $CUDA_FULL (nvidia/cuda:$CUDA_FULL-devel-ubuntu24.04), card generations: $GENS"
  echo "carries libnccl.so.2, libcudart, libcublas and libcublasLt: needs only NVIDIA's driver"
} > BUILD-INFO
cd ../..
tar -czf "/out/$name.tar.gz" --transform "s,^build/bin,$name," build/bin
echo "built /out/$name.tar.gz"
IN

short=${cuda%.*}
cccl=$([ "$(printf '%s\n' "$cuda" 13.5 | sort -V | head -1)" = "$cuda" ] && [ "$cuda" != 13.5 ] && echo v3.4.3 || true)
bash -n "$work/inside.sh" || die "inside.sh does not parse"
docker run --rm -v "$work:/p:ro" -v "$out:/out" -v "$src:/src" -e PATCHED=$patched -e ARCHS="$archs" -e CCCL="$cccl" \
  -e CUDA_FULL="$cuda" -e CUDA_SHORT="$short" "nvidia/cuda:$cuda-devel-ubuntu24.04" bash /p/inside.sh
