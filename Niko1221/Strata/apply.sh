#!/usr/bin/env bash
# Apply the patches in patches/ to a Strata git checkout, as commits (git am), in their order.
#
#   apply.sh [-C DIR] [--branch NAME]
#
# Options:
#   -C DIR          the Strata checkout (default: the current directory)
#   --branch NAME   first create (or reset) branch NAME at the current commit and switch to it
#
# Every patch becomes one commit. If one does not apply, nothing is left behind: the checkout goes back to the commit it
# was on. The patches were last tested on the Strata release named in BASE.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dir=.
branch=

die() { echo "apply.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    -C) dir=${2:?-C needs a directory}; shift 2 ;;
    --branch) branch=${2:?--branch needs a name}; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
done

cd "$dir" 2>/dev/null || die "no directory $dir"
top=$(git rev-parse --show-toplevel 2>/dev/null) || die "$dir is not a git checkout (clone Strata with git first)"
cd "$top"
[ -f engine/src/split/src/engine.cu ] && [ -f terminal/serve/server.py ] || die "$top does not look like Strata"
gitdir=$(git rev-parse --git-dir)
[ ! -d "$gitdir/rebase-apply" ] && [ ! -d "$gitdir/rebase-merge" ] ||
  die "a git am or rebase is in progress in $top; finish or abort it first"
git diff --quiet && git diff --cached --quiet ||
  die "$top has uncommitted changes; commit or stash them first (git stash)"

# git am needs a committer; use a neutral one when none is configured.
if ! git var GIT_COMMITTER_IDENT >/dev/null 2>&1; then
  export GIT_COMMITTER_NAME="patches" GIT_COMMITTER_EMAIL="patches@localhost"
fi

if [ -n "$branch" ]; then
  git switch -q -C "$branch"
fi
start=$(git rev-parse HEAD)

if ! out=$(git am -q -3 --no-gpg-sign "$here"/patches/*.patch 2>&1); then
  echo "$out" | grep -E '^(CONFLICT|error: patch failed|Patch failed at)' | sed 's/^/  /' >&2 || true
  git am --abort >/dev/null 2>&1 || true
  git reset -q --hard "$start"
  echo "apply.sh: the patches do not apply to this Strata ($(git log -1 --format='%h %cs' "$start"))." >&2
  echo "Nothing was changed. They were last tested on Strata $(cut -d' ' -f2 "$here/BASE"); to use them now:" >&2
  echo "  git -C $top fetch --tags && git -C $top switch -c patched $(cut -d' ' -f2 "$here/BASE") && $0 -C $top" >&2
  exit 2
fi

echo "Applied $(git rev-list --count "$start"..HEAD) patches on $(git rev-parse --short "$start")."
echo "To undo: git -C $top reset --hard $(git rev-parse --short "$start")"
echo
echo "Build the all-cards split engine (NVIDIA, Linux; ARCH is your cards' compute capability, 86 for RTX 30, 89 for RTX 40;"
echo "CARDS the card counts to build; PEER=1 adds the peer push, which needs a driver that allows P2P between your cards):"
echo "  SRC=$top B=$top/build-split CUDA=/usr/local/cuda ARCH=86 CARDS=\"2 3\" PEER=1 bash $top/tools/packaging/build_split_cuda.sh"
echo "Cards of different memory sizes: add FF_MAX=448 for two cards (the widest slice one card may take), then run with"
echo "FNX_FF_SPLIT=mem (0024, 0025)."
