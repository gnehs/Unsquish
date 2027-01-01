#!/bin/sh
# Run the app's end-to-end tests and check the videos they write: scripts/batch-test.sh [fast]
# With `fast`, only those of the fast and balanced modes, which need no weights.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/inference/out/batch-test"
rm -rf "$dir" && mkdir -p "$dir"
for name in first second quick; do cp "$root/inference/clips/demo_180p_5s_audio.mp4" "$dir/$name.mp4"; done
clip() { ffmpeg -v error -i "$root/inference/clips/demo_540p_5s.mp4" -an -frames:v 16 -vf "$2" "$dir/$1.mp4"; }
clip wide null
clip tall crop=304:540,scale=360:640
# Stored on its side, as a phone stores a portrait video.
ffmpeg -v error -display_rotation 90 -i "$dir/wide.mp4" -c copy "$dir/turned.mp4"
# 12 megapixels: its x4 is a larger JPEG than ffmpeg writes.
ffmpeg -v error -i "$dir/wide.mp4" -frames:v 1 -vf scale=4032:3024 -q:v 2 "$dir/photo.jpg"
# The test host has no data directory, so point the app at the weights it downloaded.
export UNSQUISH_WEIGHTS="$HOME/Library/Application Support/app.unsquish/weights"
check() {
  got=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,nb_frames -of csv=p=0 "$dir/$1")
  [ "$got" = "$2" ] || { echo "$1: got $got, want $2"; exit 1; }
  [ "${3:-}" = silent ] && { echo "$1: $got"; return; }
  ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$dir/$1" | grep -q aac || { echo "$1: no audio"; exit 1; }
  echo "$1: $got with audio"
}
(cd "$root/app" && nsh test fast.test.tsx --target macos)
check quick.x4.fast.mp4 hevc,1248,80
check quick.x2.balanced.mp4 hevc,624,80
check wide.x2.fast.mp4 hevc,1280,16 silent
check tall.x2.fast.mp4 hevc,540,16 silent
check turned.x2.fast.mp4 hevc,1080,16 silent
got=$(sips -g pixelWidth -g pixelHeight "$dir/photo.x4.fast.jpg" | awk '/pixel/ { printf "%s ", $2 }')
[ "$got" = "16128 12096 " ] || { echo "photo.x4.fast.jpg: got $got"; exit 1; }
echo "photo.x4.fast.jpg: $got"
[ "${1:-}" = fast ] && exit
(cd "$root/app" && nsh test batch.test.tsx --target macos)
check first.x4.mp4 hevc,1248,80
check second.x2.mp4 hevc,624,80
