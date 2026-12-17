#!/bin/zsh
# Run a GPU-heavy command (a benchmark, a parity test, a relayvsr run) alone on the GPU.
#
#     scripts/gpu.sh cargo test -p relayvsr --release -- --ignored
#
# Takes a lock shared by every session working in this repository, then waits until no
# relayvsr started outside the lock (by the Unsquish app) is running. The lock is held by
# the command's process, so it is released when the command exits, even if it crashes.
set -eu
lock=${UNSQUISH_GPU_LOCK:-$HOME/Library/Caches/unsquish-gpu.lock}
owner=$lock.owner
watch=${UNSQUISH_GPU_WATCH:-relayvsr}
if [[ $# -eq 0 ]]; then
  print -u2 "usage: scripts/gpu.sh <command> [args...]"
  exit 2
fi
if ! lockf -k -t 0 "$lock" true 2>/dev/null; then
  print -u2 "gpu.sh: waiting for the GPU lock, held by: $(cat "$owner" 2>/dev/null || print unknown)"
fi
exec lockf -k "$lock" zsh -c '
  owner=$1 watch=$2; shift 2
  print -r -- "pid $$, $(date +%H:%M:%S), in ${PWD/#$HOME/~}: $*" > "$owner"
  announced=
  while pgrep -qx "$watch"; do
    [[ -n $announced ]] || print -u2 "gpu.sh: waiting for a $watch run started by the app"
    announced=1
    sleep 5
  done
  "$@"
  code=$?
  rm -f "$owner"
  exit $code
' gpu "$owner" "$watch" "$@"
