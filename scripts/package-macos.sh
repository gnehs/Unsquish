#!/bin/sh
# Build Unsquish.app with relayvsr inside it, and a disk image of it, in target/package:
#   scripts/package-macos.sh [version]
# The version defaults to app/nsh.json's. Both are signed ad hoc, as the app has no Developer ID.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
version=${1:-$(sed -n 's/^  "version": "\(.*\)",$/\1/p' "$root/app/nsh.json")}
out="$root/target/package"
app="$out/Unsquish.app"

cargo build --release --locked -p relayvsr --bin relayvsr --manifest-path "$root/Cargo.toml"

rm -rf "$out" && mkdir -p "$out"
(cd "$root/app" && nsh package --target macos --app-version "$version" -o "$out")

# The app finds relayvsr here when it is in Applications. Add it before signing: the signature
# seals everything in the bundle.
cp "$root/target/release/relayvsr" "$app/Contents/MacOS/relayvsr"
codesign --force --sign - "$app/Contents/MacOS/relayvsr"
codesign --force --sign - "$app"
codesign --verify --strict "$app"

staging="$out/dmg"
mkdir -p "$staging"
cp -R "$app" "$staging/"
ln -s /Applications "$staging/Applications"
hdiutil create -quiet -volname Unsquish -srcfolder "$staging" -format UDZO -ov "$out/Unsquish_$version.dmg"
rm -rf "$staging"
echo "$out/Unsquish_$version.dmg"
