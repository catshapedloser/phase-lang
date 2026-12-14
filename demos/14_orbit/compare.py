"""Build in a temporary directory and check pixels before timing."""
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ["PATH"] += os.pathsep + str(Path.home() / ".cargo/bin")
with tempfile.TemporaryDirectory() as folder:
    phase, rust, cpp = [str(Path(folder) / s) for s in ("phase", "rust", "cpp")]
    sdl = os.environ.get("SDL2_LIB", "/opt/homebrew/lib/libSDL2.dylib")
    subprocess.run(["phase", "build", "orbit.ph", "--opt-level", "3",
                    "--link-c", sdl, "-o", phase], check=True)
    subprocess.run(["rustc", "-O", "orbit.rs", "-o", rust], check=True)
    subprocess.run(["clang++", "-std=c++17", "-O3", "-ffp-contract=off",
                    "orbit.cpp", "-o", cpp], check=True)
    programs = {"Phase": [phase, "-b"], "Rust": [rust], "C++": [cpp]}
    frames = [subprocess.check_output([p, "-v"]) for p in (phase, rust, cpp)]
    if subprocess.check_output([phase, "-w"]) != frames[0]:
        raise ValueError("Parallel pixel comparison failed")
    if len(frames[0]) != 768 * 432 * 8 or not frames[0] == frames[1] == frames[2]:
        raise ValueError("Pixel comparison failed")
    print("Identical escape counts", len(frames[0]), "pixels", sum(frames[0]), "iterations")
    samples = {name: [] for name in programs}
    order = list(programs)
    for _ in range(3):
        for name in order:
            data = list(map(int, subprocess.check_output(programs[name]).split()))
            if len(data) != 12 or data[1::2] != [14079596993009] * 6:
                raise ValueError(name + " checksum failed")
            samples[name].extend(ns / 1e6 for ns in data[2::2])
        order = order[1:] + order[:1]
    samples["Phase parallel"] = []
    for _ in range(3):
        data = list(map(int, subprocess.check_output([phase, "-m"]).split()))
        if len(data) != 12 or data[1::2] != [14079596993009] * 6:
            raise ValueError("Parallel checksum failed")
        samples["Phase parallel"].extend(ns / 1e6 for ns in data[2::2])
    for name, times in samples.items():
        print(name, "median ms", round(statistics.median(times), 2),
              "samples", *(round(t, 2) for t in times))
