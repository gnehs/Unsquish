#!/bin/sh
# Renders an Icon Composer document with ictool. Usage: icon/render.sh <doc.icon> <out.png> [rendition] [size] [platform]
set -e
"/Applications/Icon Composer.app/Contents/Executables/ictool" "$1" --export-image --output-file "$2" \
  --platform "${5:-macOS}" --rendition "${3:-Default}" --width "${4:-1024}" --height "${4:-1024}" --scale 1 >/dev/null
