#!/bin/sh
# Regenerates Unsquish.icon and renders it to AppIcon.png, the icon nsh.json gives `nsh package`.
# ictool's macOS rendition fills its canvas, but a macOS app icon keeps its 824 px body centered in a
# 1024 px canvas, so render at 824 and pad. Needs Node, Icon Composer and ImageMagick.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
node "$DIR/build.mjs"
"$DIR/render.sh" "$DIR/Unsquish.icon" "$DIR/AppIcon.png" Default 824
magick "$DIR/AppIcon.png" -background none -gravity center -extent 1024x1024 -strip "$DIR/AppIcon.png"
# The start page shows the icon upscaled: the same body in 18 by 18 blocks.
magick "$DIR/AppIcon.png" -gravity center -crop 824x824+0+0 +repage -filter box -resize 18x18! -channel A -threshold 50% +channel -filter point -resize 824x824! \
  -background none -extent 1024x1024 -strip "$DIR/AppIcon.pixels.png"
