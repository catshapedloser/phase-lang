#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{phase,rust,cpp}{.raw,.run}; rmdir "$tmp"' EXIT
phase build match.ph --opt-level 3 -o "$tmp/phase.run"
rustc -O match.rs -o "$tmp/rust.run"
clang++ -std=c++17 -O3 match.cpp -o "$tmp/cpp.run"
for lang in phase rust cpp; do
  "$tmp/$lang.run" > "$tmp/$lang.raw"
done
python3 video.py "$tmp" "${1:-$PWD/DropShift.mp4}"
