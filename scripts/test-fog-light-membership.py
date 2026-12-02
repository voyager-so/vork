"""Compare bounded point-lit fog across one leg and several straight propagation legs."""
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

from render_exr import read_exr

# Single-leg staged session reference on NVIDIA L4 at 7a7f8f7dcf, 4096 spp
# each at seeds 37, 53 and 71. Straight segmentation preserves the radiance.
REFERENCE = 0.004860906

fixture = Path(__file__).resolve().parents[1] / "crates/vork-render/tests/fixtures/path-dispersion/bounded-fog.json"
scene = json.loads(fixture.read_text())
camera, light, carrier = [next(n for n in scene["nodes"] if n["name"] == name)
                          for name in ("camera", "key", "carrier")]
scene["nodes"] = [camera, light, carrier]
scene["render"]["background"] = [0, 0, 0]
scene["render"]["resolution"] = [32, 24]
light["translation"] = [0.8, 0, 1.16]
scene["materials"]["bound"]["inputs"]["scattering"] = [0.01] * 3


def render(folder, label):
    source = folder / f"{label}.json"
    source.write_text(json.dumps(scene))
    requests = [dict(op="open", scene=str(source)),
                dict(op="render", at=0, out=str(folder / f"{label}.%06d.exr"),
                     profile="std/path", exr_codec="none", diagnostics=True,
                     set=dict(samples=1024, denoise=False, seed=17))]
    result = subprocess.run([sys.argv[1], "session"],
                            input="".join(json.dumps(r) + "\n" for r in requests),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for line in result.stdout.splitlines():
        reply = json.loads(line)
        assert reply["ok"], reply
    receipt, = folder.glob(f"{label}.*.timings.json")
    frame, = json.loads(receipt.read_text())["samples"]
    assert frame["path_kernel"] == "staged path engine", frame["path_kernel"]
    assert frame["invalid_pixel_count"] == 0 and not frame.get("dropped_path_samples"), frame
    picture, = folder.glob(f"{label}.*.exr")
    channels, width, height = read_exr(picture)
    assert (width, height) == (32, 24)
    return mean(channels["R"])


with tempfile.TemporaryDirectory() as directory:
    folder = Path(directory)
    single = render(folder, "single")
    # Only carrier 32 intersects the view. Short straight legs divide the
    # illuminated slab without changing the physical ray or the medium.
    scene["nodes"][2:2] = [dict(carrier, name=f"offscreen{i}", translation=[100+i*4, 0, 0])
                            for i in range(32)]
    scene["programs"]["straight"] = {"source": "struct Inputs {}; PropagationStep propagation(PropagationContext c,Inputs i) {PropagationStep s;s.direction=c.direction;s.distance=.2;return s;}"}
    scene["propagation"] = {"program": "straight", "bounds": [[-3,-3,0],[3,3,2]]}
    multiple = render(folder, "multiple")
    print(dict(reference=REFERENCE, single=single, multiple=multiple))
    for actual in (single, multiple):
        assert abs(actual / REFERENCE - 1) < 0.1, (actual, REFERENCE)

    # Isolate analytic fog lighting with a rectangle outside the camera view.
    scene["nodes"] = [camera, light, carrier]
    light.update(shape="rectangle", translation=[2, 0, 1.2], target=[0, 0, 1.2], size=0.8)
    sensor_scene = json.loads(fixture.with_name("sensor-lit-reads.json").read_text())
    sensor = sensor_scene["programs"]["sensor-camera"]["source"]
    scene["programs"]["sensor-camera"] = {"source": sensor.replace(
        "struct Inputs {};", "struct Inputs {float gain=1.;};").replace(
        "return float3(1.);", "return float3(c.path_length>=0. ? i.gain : 0.);")}
    camera["material"] = {"program": "sensor-camera", "inputs": {"gain": 1.0}}
    unit = render(folder, "unit")
    camera["material"]["inputs"]["gain"] = 0.5
    half = render(folder, "half")
    assert unit > 0 and abs(half/unit - 0.5) < 0.01, (unit, half)
    print(dict(unit=unit, half=half, ratio=half/unit))
