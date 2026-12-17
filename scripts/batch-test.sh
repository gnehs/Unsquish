#!/bin/sh
# Run the app's end-to-end batch test and check the two videos it writes.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/inference/out/batch-test"
rm -rf "$dir" && mkdir -p "$dir"
for name in first second; do cp "$root/inference/clips/demo_180p_5s_audio.mp4" "$dir/$name.mp4"; done
# The test host has no data directory, so point the app at the weights it downloaded.
export UNSQUISH_WEIGHTS="$HOME/Library/Application Support/app.unsquish/weights"
(cd "$root/app" && nsh test batch.test.tsx --target macos)
check() {
  got=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,nb_frames -of csv=p=0 "$dir/$1")
  [ "$got" = "$2" ] || { echo "$1: got $got, want $2"; exit 1; }
  ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$dir/$1" | grep -q aac || { echo "$1: no audio"; exit 1; }
  echo "$1: $got with audio"
}
check first.x4.mp4 hevc,1248,80
check second.x2.mp4 hevc,624,80
