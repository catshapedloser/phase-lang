# Drop Shift in Phase, Rust and C++

[Watch the match](DropShift.mp4) or inspect the [timings](DropShift.csv).

Each native program runs the same scripted demolition with four physics steps per frame. The Rust and C++ ports follow the Phase implementation directly. Each produces its own RGB stream. The compositor checks all 480 frames and scores for equality before adding the counters.

Run each build separately to avoid contention. The film shows 60 frames per second. Every half second, the counters summarize the corresponding 30 frames. Offscreen FPS covers physics and drawing into memory. Physics MS covers structural cuts and rubble movement. M cells/s counts millions of rubble grid positions scanned per second of combined compute and drawing time. The timers exclude RGB export, the HUD, display and encoding.

This is one recorded run on an Apple M5 Pro. It measures these implementations only. The interactive game remains in Phase.

To make another recording on macOS, run `./record.sh /tmp/replay.mp4` with Phase, Rust, Clang, FFmpeg and Python 3 with Pillow installed. The compositor uses macOS supplemental fonts.
