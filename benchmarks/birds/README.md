# Million-bird comparisons

**Draft and final measurements are recorded in [RESULTS.md](../RESULTS.md).** Preview timings there are carried forward from an earlier build. Path timings are not recorded there.

The forkable inputs cover the
original `birds2` film and the later `skim`, `dive` and `reveal` cameras. Each has
one million simulated birds and nine authored foreground birds. The templates and
compute programs retain the measured shot's content; wing phases are generated
as binary float32 instead of a million inline JSON numbers. Downloaded assets
come from the hash-pinned [murmuration preparation recipe](../../examples/murmuration/).
Keep its [credits](../../examples/murmuration/CREDITS) with renders.

## Rerun the vork clips

From the checkout root, use an installed vork build and a real supported GPU.
The public Murmuration preparer stages the assets and initial buffers shared by
all four templates. Choose the template, shader series and frame range together.

| Shot | Shader series | First frame | Last frame | Frames |
|---|---|---:|---:|---:|
| `birds2` | `birds2` | 144 | 335 | 192 |
| `skim` | `birds3` | 216 | 407 | 192 |
| `dive` | `birds3` | 216 | 455 | 240 |
| `reveal` | `birds3` | 288 | 575 | 288 |

```sh
shot=skim
series=birds3
first=216
last=407
out=$(mktemp -d)
python3 examples/murmuration/prepare_launch.py "$out"
cp benchmarks/birds/"$shot".json.in "$out/scene.json"
cp benchmarks/birds/shaders/"$series"/*.slang "$out/"
vork setup
for profile in std/previs std/final; do
    vork render "$out/scene.json" --profile "$profile" --at "$((first / 24))" \
        --diagnostics --out "$out/${profile##*/}-warmup.png"
    time vork render "$out/scene.json" --profile "$profile" \
        --frame-start "$first" --frame-end "$last" --diagnostics --out "$out/${profile##*/}.mp4"
done
```

Time asset preparation and setup separately. Each profile gets a full-resolution
still warmup before the timed movie. For five repetitions, repeat the timed
command with a fresh output filename each time. Record the build, commands and
wall times. This workflow uses the current previs and final profiles. The
historical draft4 + OIDN movies used a 320×180 still warmup, build `81ae2b075`,
seed 11 and the table settings.



## Recorded Blender comparisons

The paired runner and Blender 5.2.1 adapters are private, so the public workflow
reruns the vork movies only. Internal tooling baked actual simulation
checkpoints before timing and passed the completed flock to Blender as
geometry-node instances. Blender timings cover updating and drawing that state
after the flock simulation. Blender's procedural vegetation, analytic
sun disk, bloom, camera roll and authored wing mask are not fully equivalent;
material translation and subframe bird motion are approximations. Compare the
rendered frames yourself; these are timing comparisons, not equal-quality speedups.

Blender renders one first frame and eight distributed warm frames at 16 samples
with EEVEE ray tracing, plus a four-sample preview with ray tracing off. Compare a
four-sample vork movie with the four-sample projection, not the 16-sample one. Cycles is
sampled separately. The results label projected whole-movie times explicitly.
No sparse frame extrapolation is a measured Blender movie. It excludes scene
construction, process startup, simulation and video encoding, which are different
from vork's complete movie command boundary. `birds2` also includes an EEVEE
four-sample ray-tracing-on row. Setup/load/save and every frame have event receipts.
