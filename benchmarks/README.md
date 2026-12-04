# Rendering benchmarks

**Draft and final measurements are recorded in [RESULTS.md](RESULTS.md).** Preview timings there are carried forward from an earlier build. Path timings are not recorded there.

The ten small scenes cover blocking, a moving car proxy, crowd, interior,
night lights, camera push-in, rack focus, street, turntable and walking animation.
Procedural GLBs in
`assets/` are CC0; the animated Fox retains its attribution in
[assets/README.md](assets/README.md). The turntable downloads hash-pinned ToyCar
assets with `python3 benchmarks/fetch.py`. All other inputs are already included.
The car is a proxy, not a photographed car or a production vehicle asset.

## Rerun

Use an installed build and a real supported GPU, then run from the checkout root:

```sh
python3 benchmarks/fetch.py
python3 benchmarks/run.py --vork vork --out /tmp/vork-benchmark
```

The runner resolves named profiles but forces `denoise=false`. By default it
selects only B scenes and previs/final/path, omits draft, and does not set seed 11.
It does not reproduce the historical denoised final8 tables or their C/D scenes.
Those measurements use build `81ae2b075` and the settings listed with each table.

It records setup, a separate per-scene warmup, five warm process
times, commands, exit codes, diagnostics and PNGs. Setup uses the existing cache;
this is not a cold-cache benchmark. Use a new `VORK_CACHE_DIR` to measure first use
and record that choice. `--resolution 320x180 --repetitions 1` is a smoke run only.
`std/previs` runs are previews, with different lighting/shadows; report them
separately from final/path. No timings are projections. Inspect every image and
report failures, hardware, driver, build, cache state and quality differences.

## Recorded Blender comparisons

An internal tool prepared Blender projects from the same assets, cameras and
lights. Preparation was verified for all ten scenes on Blender 5.2.1. That check
covered preparation only. The Blender projects and preparation tool are private,
so the published inputs support reruns of the vork side of the comparison.

Import and save were outside the measured time. Each render used a fresh
process, with Blender frame 0 aligned to vork time 0 for stills. For full clips,
the tool translated camera and material tracks and clip selection. glTF material
translation, shutter integration and renderer sampling differ.


## Full preview clips

The vork runner accepts `--scenes B-blocking,B-push-in` to select inputs and
`--video` to render all 240 frames. The default is every `B-*.json`.

```sh
python3 benchmarks/run.py --profiles previs --video --out /tmp/vork-preview
```

The recorded EEVEE runs use 64 samples and ray tracing. Workbench is a studio
preview without the same lighting or shadows. Encoding paths differ. Keep these
qualifications next to any ratio. Numerical settings do not establish equal
quality. Inspect the outputs before publishing. The measured clip commands
include process startup and video encoding, with preparation, setup and warmup
recorded separately.

## Million birds

[The bird benchmark](birds/README.md) ships all four shot templates and the
corresponding compute programs for birds2, skim, dive and reveal. The page shows
how to render the full vork clips and explains how the recorded Blender
sparse-frame projections exclude simulation cost. [RESULTS.md](RESULTS.md) records the `std/draft` and
`std/final` measurements from build `81ae2b075` under their original preset names.

## Matched video comparisons

Use two or more representative motion windows and a fresh output directory.
The command requires `ffmpeg` with the `ssim` filter and `ffprobe` on PATH.

```sh
python3 benchmarks/compare_render.py shot.json --vork vork --out /tmp/shot-ab \
  --window 12-23 --window 100-111 --resolution 960x540 --reference 12 --candidate 8
```

Frame ranges include both endpoints. Each window gets a discarded warmup for
each sample count, then three alternating-order pairs. The scene, seed, filter,
profile and dimensions are shared. `comparison.json` records each command, the
render-loop time and device, per-window median paired reduction, worst decoded
RGB SSIM and new frozen transitions. Scores, clips and renderer metadata stay
alongside the report. The default acceptance criteria require 10% shorter
render-loop time and SSIM of at least 0.985 on every frame of every tested window,
with no new freeze. Read `accepted` separately from successful measurement.
Playback and visual review of the intended edit still matter, especially at cuts.
