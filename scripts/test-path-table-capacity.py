"""Run with python3 and a release vork on PATH. Requires Pillow and a staged-path GPU."""
import json
from pathlib import Path
import subprocess
import tempfile
from time import sleep

from PIL import Image


def scene(root, count, channel):
    images, materials, nodes = {}, {}, [dict(type="camera", translation=[0, 0, 3])]
    for i in range(count):
        name = f"tile{i:03}"
        last = i == count - 1
        image = root / f"{name}-{count}.png"
        color = tuple(255 if c == channel else 0 for c in range(3)) if last else (128 + i, 0, 0)
        Image.new("RGB", (1, 1), color).save(image)
        images[name] = dict(file=image.name)
        materials[name] = dict(inputs=dict(base_weight=0, emission_luminance=1,
                                           emission_color=dict(image=name)))
        nodes.append(dict(type="mesh", name=name, geometry="plane", materials=[name],
                          translation=[0 if last else 10 + i, 0, 0]))
    plane = dict(attributes=dict(
        POSITION=dict(type="vec3", data=[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]),
        TEXCOORD_0=dict(type="vec2", data=[[0, 0], [1, 0], [.5, 1]])))
    path = root / f"scene-{count}.json"
    path.write_text(json.dumps(dict(version=2, render=dict(resolution=[32, 32]),
                                    geometry=dict(plane=plane), nodes=nodes,
                                    materials=materials, images=images)))
    return path


def ask(process, request):
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    reply = json.loads(process.stdout.readline())
    if not reply["ok"]:
        raise RuntimeError(reply["error"])


def run():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        small, large = ((scene(root, count, channel), channel) for count, channel in ((1, 1), (70, 2)))
        for order in [(small, large), (large, small)]:
            with subprocess.Popen(["vork", "session"], text=True, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE) as process:
                try:
                    for path, channel in order:
                        ask(process, dict(op="open", scene=str(path)))
                        output = root / "sample.png"
                        for _ in range(12):
                            ask(process, dict(op="render", at=0, out=str(output), profile="std/path",
                                              diagnostics=True, set=dict(samples=1, denoise=False)))
                            receipt, = root.glob("sample.*.timings.json")
                            frame, = json.loads(receipt.read_text())["samples"]
                            receipt.unlink()
                            if not frame.get("variants_pending"):
                                break
                            output.unlink()
                            sleep(.25)
                        else:
                            raise RuntimeError(f"{path.name}: material variants did not finish")
                        if frame["path_kernel"] != "staged path engine":
                            raise RuntimeError(f"{path.name}: expected staged path, got {frame['path_kernel']}")
                        with Image.open(output) as image:
                            rgb = image.convert("RGB").getpixel((16, 16))
                        if any(rgb[channel] <= value + 32 for c, value in enumerate(rgb) if c != channel):
                            raise RuntimeError(f"{path.name}: expected dominant RGB channel {channel}, got {rgb}")
                        output.unlink()
                finally:
                    process.stdin.close()
            if process.returncode:
                raise RuntimeError(f"session exited {process.returncode}")
            print("Passed", " -> ".join(path.stem for path, _ in order), flush=True)


if __name__ == "__main__":
    run()
