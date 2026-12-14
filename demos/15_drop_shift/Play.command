#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/drop"; rmdir "$tmp"' EXIT
phase build drop.ph --opt-level 3 --link-c "${SDL2_LIB:-/opt/homebrew/lib/libSDL2.dylib}" -o "$tmp/drop"
"$tmp/drop" "$@"
