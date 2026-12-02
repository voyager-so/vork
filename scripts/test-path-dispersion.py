#!/usr/bin/env python3
"""Render spectral feature pairs on the staged engine and check scene-linear means."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

from render_exr import read_exr

FIXTURES = Path(__file__).resolve().parents[1] / "crates/vork-render/tests/fixtures/path-dispersion"
# Half-open rectangles at 128 x 72. The fog, field, catcher and hair targets
# are averages of staged seed means (b39935cdb467, NVIDIA L4, 1024 spp each,
# seeds 17 and 391). The lit cards use the analytic point-light response.
PATCHES = [
    ("world-fog", "whole frame", "R", (0, 0, 128, 72), .020552, .001),
    ("bounded-fog", "center tile", "B", (42, 24, 85, 48), .116618, .003),
    ("emitting-field", "receiver left of glass", "R", (28, 20, 45, 46), .205615, .007),
    ("catcher", "unshadowed plate", "R", (34, 23, 35, 24), .133096, .003),
    ("lit-reads", "point-lit card", "R", (34, 23, 35, 24), .117655, .002),
    ("sensor-lit-reads", "identity-sensor point-lit card", "R", (34, 23, 35, 24), .117655, .002),
    ("hair", "left strands", "R", (30, 28, 55, 57), .101491, .001),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        for scene, patch, channel, (x0, y0, x1, y1), expected, tolerance in PATCHES:
            stem = Path(directory) / scene
            requests = [
                dict(op="open", scene=str(FIXTURES / f"{scene}.json")),
                dict(op="render", at="1/2", out=str(stem) + ".%06d.exr", diagnostics=True,
                     profile="std/path", exr_codec="none",
                     set=dict(samples=1024, denoise=False, seed=17)),
            ]
            result = subprocess.run([args.binary.resolve(), "session"],
                                    input="".join(json.dumps(r) + "\n" for r in requests),
                                    stdout=subprocess.PIPE, text=True, check=True)
            for line in result.stdout.splitlines():
                reply = json.loads(line)
                assert reply["ok"], reply
            receipt, = stem.parent.glob(scene + ".*.timings.json")
            frame, = json.loads(receipt.read_text())["samples"]
            assert frame["invalid_pixel_count"] == 0, (scene, frame["invalid_pixels"])
            assert frame["path_kernel"] == "staged path engine", frame["path_kernel"]
            picture, = stem.parent.glob(scene + ".*.exr")
            channels, width, height = read_exr(picture)
            assert (width, height) == (128, 72)
            actual = mean(channels[channel][y * width + x]
                          for y in range(y0, y1) for x in range(x0, x1))
            print(f"{scene} {patch} {channel}: {actual:.6f} (expected {expected} ± {tolerance})")
            assert abs(actual - expected) <= tolerance, (scene, patch, actual)


if __name__ == "__main__":
    main()
