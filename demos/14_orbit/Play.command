#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/orbit"; rmdir "$tmp"' EXIT
phase build orbit.ph --opt-level 3 --link-c "${SDL2_LIB:-/opt/homebrew/lib/libSDL2.dylib}" -o "$tmp/orbit"
echo "Drag to reshape. Hold right click to zoom. Esc closes Orbit."
"$tmp/orbit"
