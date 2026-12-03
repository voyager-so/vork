"""Render shared mesh instances and compare them with explicitly assigned glTF materials."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageStat


def main(root):
    points = [-0.45, -0.45, 0, 0.45, -0.45, 0, 0, 0.45, 0]
    (root / "tri.bin").write_bytes(struct.pack("<9f", *points))
    colors = {"Green": [0.02, 0.8, 0.02], "Red": [0.8, 0.02, 0.02], "Blue": [0.02, 0.02, 0.8]}
    mesh = {"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}
    source = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "Body", "mesh": 0, "translation": [-0.5, 0, 0]},
                  {"name": "Cap", "mesh": 0, "translation": [0.5, 0, 0]}],
        "meshes": [mesh], "materials": [{"name": "Paint"}],
        "buffers": [{"uri": "tri.bin", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [-0.45, -0.45, 0], "max": [0.45, 0.45, 0]}],
    }
    (root / "shared.gltf").write_text(json.dumps(source))
    source["meshes"].append({"primitives": [{"attributes": {"POSITION": 0}, "material": 1}]})
    source["nodes"][1]["mesh"] = 1
    source["materials"].append({"name": "CapPaint"})
    (root / "explicit.gltf").write_text(json.dumps(source))

    def render(name, file, overrides):
        nodes = [{"type": "camera", "translation": [0, 0, 6], "target": [0, 0, 0]}]
        for y, bindings in zip((-0.55, 0.55), overrides):
            nodes.append({"type": "asset", "file": file, "translation": [0, y, 0], **bindings})
        scene = {"version": 2, "render": {"resolution": [96, 96]}, "nodes": nodes,
                 "materials": {color: {"inputs": {"emission_luminance": 1, "emission_color": value}}
                               for color, value in colors.items()}}
        path = root / (name + ".json")
        path.write_text(json.dumps(scene))
        picture = path.with_suffix(".png")
        subprocess.run([os.environ.get("VORK_BIN", "vork"), "render", str(path), "--out", str(picture),
                        "--profile", "std/final", "--set", "samples=4", "--set", "seed=42", "--set", "denoise=false"], check=True)
        with Image.open(picture) as image:
            return image.convert("RGB")

    # Two placements reuse one file. Both use the same mesh twice within each placement.
    local = render("local", "shared.gltf", [
        {"materials": {"*": "Green"}, "nodes": {"Cap": {"materials": {"Paint": "Blue"}}}},
        {"materials": {"Paint": "Green"}, "nodes": {"#0": {"materials": {"*": "Red"}}}},
    ])
    reference = render("reference", "explicit.gltf", [
        {"materials": {"Paint": "Green", "CapPaint": "Blue"}},
        {"materials": {"Paint": "Red", "CapPaint": "Green"}},
    ])
    channels = reference.split()
    for i, channel in enumerate(channels):
        other = ImageChops.lighter(channels[(i + 1) % 3], channels[(i + 2) % 3])
        dominant = ImageChops.subtract(channel, other).histogram()
        assert sum(dominant[31:]) > 20, "the reference must show each finish"
    delta = ImageStat.Stat(ImageChops.difference(local, reference))
    assert max(delta.rms) < 1, f"effective materials differ (RGB RMS {delta.rms})"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
