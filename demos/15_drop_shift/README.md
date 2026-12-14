# Drop Shift

Five clicks. Bring down 70% of the skyline. Aim for the gold stripes on the pillars.

![Scripted game replay](play.gif)

Run `./Play.command` on an Apple silicon Mac with Phase and Homebrew SDL2 installed. Space toggles the frame limiter. R rebuilds the city. Esc quits.

Phase handles the game, physics, graphics and counters. SDL2 handles the window, input and presentation. A cut removes a circle of material. A flood fill from the ground finds what is still standing. Everything else turns into rubble. The score counts the share of original material removed or detached.

The display updates every quarter second.

* FPS counts completed game frames per second, including the limiter and presentation. The monitor may show fewer frames.
* SIM MS averages time spent cutting, checking supports and moving rubble per frame.
* M CELLS/S counts millions of grid positions scanned by the rubble simulation per second. Each sweep checks 94,166 positions. The fixed rate targets 240 sweeps per second, so expect about 22 even when FPS changes.

Run `SDL_VIDEODRIVER=dummy ./Play.command replay > /dev/null` for a scripted test of clicks, victory, reset, loss, frame limiting and exit. The preview uses sampled frames from a hidden Mac window. Physical controls remain untested.

## Follow up prompt

Port Drop Shift's support search and rubble simulation to Rust and C++. Replay identical clicks at fixed simulation ticks. Check every grid cell and score after each tick before comparing median and p95 physics time. Measure visible frame pacing and input latency separately on macOS.
