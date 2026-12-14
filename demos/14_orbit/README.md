# Orbit

Drag to reshape a Julia set. Hold the right mouse button to zoom into the center. Press Esc to quit.

![Orbit drag replay](orbit.gif)

On Apple silicon with Phase and Homebrew SDL2 installed, run `./Play.command`. Set `SDL2_LIB` for another SDL2 library path. Phase handles input, math, color and rendering. SDL2 supplies the window and events.

## Eight frames on an Apple M5 Pro

| Single thread | Median |
| :--- | ---: |
| C++ | 139.67 ms |
| Phase | 141.39 ms |
| Rust | 147.76 ms |

Phase's parallel loop took **9.69 ms** for the same batch, 14.6 times as fast as serial Phase. Only Phase ran in parallel.

Run `python3 compare.py` with Phase 0.1.0, rustc 1.99.1 and Apple Clang 21 or compatible tools. The script compares all 2,654,208 escape counts byte for byte before timing. Each batch does 84,692,195 iterations using double precision and a limit of 192 per pixel. The benchmark excludes color, display, checksums and compilation. Each serial program runs in three rotating orders with one warmup and five measured batches per process. Parallel Phase runs separately afterward. See [samples](results.txt).

The preview replays a scripted drag forward and backward. Headless SDL playback and pixel checks passed. Physical mouse and window behavior remain unverified.

## Follow up prompt

Add parallel Rust and C++ versions to Orbit using persistent workers. Match the Phase worker count, sampling grid and arithmetic. Require identical escape counts before timing. Rotate all implementations and report median and p95 over at least 30 batches each. Separately test drag, zoom, Escape and close on a real Mac display and measure frame time including presentation.
