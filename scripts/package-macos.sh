#!/bin/sh
# Build Unsquish.app with relayvsr inside it, and a disk image of it, in target/package:
#   scripts/package-macos.sh [version]
# The version defaults to app/nsh.json's. Both are signed ad hoc, as the app has no Developer ID.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
version=${1:-$(sed -n 's/^  "version": "\(.*\)",$/\1/p' "$root/app/nsh.json")}
out="$root/target/package"
app="$out/Unsquish.app"

# mlx-sys installs MLX's kernels (mlx.metallib) outside the target directory and names the folder
# in its CMake cache; cargo's messages say where that cache is.
mlx_out=$(cargo build --release --locked -p relayvsr --bin relayvsr --manifest-path "$root/Cargo.toml" \
  --message-format=json | python3 -c '
import json, sys
for m in map(json.loads, sys.stdin):
    if m.get("reason") == "compiler-message":
        print(m["message"]["rendered"], end="", file=sys.stderr)
    if m.get("reason") == "build-script-executed" and "#mlx-sys@" in m["package_id"]:
        print(m["out_dir"])')
metallib="$(sed -n 's/^MLX_METAL_PATH:[A-Z]*=//p' "$mlx_out/build/CMakeCache.txt")/mlx.metallib"
[ -f "$metallib" ] || { echo "mlx.metallib not found: $metallib" >&2; exit 1; }

rm -rf "$out" && mkdir -p "$out"
# nsh builds the app's runner with cargo from sources it writes to app/.nsh/rust. Its build
# stays beside them, apart from relayvsr's, so the two can be kept and restored together.
(cd "$root/app" && CARGO_TARGET_DIR="$root/app/.nsh/target" nsh package --target macos --app-version "$version" -o "$out")

# The app finds relayvsr here when it is in Applications. Add it before signing: the signature
# seals everything in the bundle.
cp "$root/target/release/relayvsr" "$app/Contents/MacOS/relayvsr"
# The binary names where mlx-sys installed MLX's kernels on this machine, which a user's Mac
# does not have; relayvsr loads them from Contents/Resources when it finds them there.
cp "$metallib" "$app/Contents/Resources/mlx.metallib"
codesign --force --sign - "$app/Contents/MacOS/relayvsr"
codesign --force --sign - "$app"
codesign --verify --strict "$app"

staging="$out/dmg"
mkdir -p "$staging"
cp -R "$app" "$staging/"
ln -s /Applications "$staging/Applications"
# LZFSE makes the image a third smaller than zlib does, in the same time.
hdiutil create -quiet -volname Unsquish -srcfolder "$staging" -format ULFO -ov "$out/Unsquish_$version.dmg"
rm -rf "$staging"
echo "$out/Unsquish_$version.dmg"
