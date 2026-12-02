<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-header-dark.png">
  <img alt="vork by Voyager" src="docs/images/readme-header-light.png" width="800">
</picture>

<p>
  <a href="https://discord.com/invite/voyagerai"><img alt="Discord" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2Fvoyagerai%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&logo=discord&logoColor=white&color=5865F2"></a>
  <a href="https://www.npmjs.com/package/@voyager-so/vork"><img alt="npm" src="https://img.shields.io/npm/v/@voyager-so/vork?label=npm&color=black"></a>
  <a href="https://pypi.org/project/vork/"><img alt="PyPI" src="https://img.shields.io/pypi/v/vork?label=PyPI&color=black"></a>
  <a href="https://x.com/ravisparikh"><img alt="Follow @ravisparikh on X" src="https://img.shields.io/badge/X-@ravisparikh-black?logo=x&logoColor=white"></a>
</p>

**vork is a GPU rendering engine for AI agents.** Build 3D scenes, VFX and
2D motion graphics as code. Your agent writes the scene, renders a preview,
looks at the result and revises it. Use scene data for ordinary shots and
write Slang GPU programs when you need a custom effect.

## 3D and VFX

https://github.com/user-attachments/assets/03cfa020-be40-483a-89af-1ef77467b7a0

**One million birds, each on its own path.** The 192-frame 1080p skim rendered in
**97 seconds** on one NVIDIA L4. [Timing](benchmarks/RESULTS.md#birds--stddraft-4--oidn-defaults-unmodified) · [Scene recipe](examples/murmuration/README.md) · [Credits](examples/murmuration/CREDITS)

**3D benchmark.** On an NVIDIA L4, vork's default final profile rendered seven
1080p test movies **1.1–2.3× faster** than Blender EEVEE, with different quality
settings and timing boundaries. [Benchmark results](benchmarks/RESULTS.md)

## 2D motion graphics

Animate charts and titles, time captions to footage, and composite text, shapes
and video. **Tide** uses Slang to paint moving waves inside letter outlines.

[![Tide, a title with turquoise waves painted inside each letter](examples/2d/path-title/still.png)](examples/2d/path-title/README.md)

[Animated bar chart](examples/2d/bar-chart/still.png) · [Captions on footage](examples/2d/kinetic-captions/still.png) · [Lower third](examples/2d/lower-third/still.png) · [Product card](examples/2d/product-card/still.png) · [All 2D scene files](examples/2d/README.md)

**2D benchmark.** In paired NVIDIA L4 tests, vork exported a logo animation and a bar chart **6–13×** faster than Remotion and took longer on heavy shadow cards. [Export timings and method](benchmarks/2d-export.md)

## Install

Get vork from [GitHub Releases](https://github.com/voyager-so/vork/releases).
Keep the runtime files together. Vulkan GPUs need ray queries and storage
buffer arrays. The installers run `vork setup` to check your adapter and warm the
final starter and shared path engine. New scenes can need additional compilation.
[Hardware and setup details](docs/help/limits.md)

### Mac

Use Apple Silicon with macOS 15 or later. The same installer also works on Linux.

```sh
curl -fL https://github.com/voyager-so/vork/releases/latest/download/install.sh -o /tmp/vork-install.sh
sh /tmp/vork-install.sh
export PATH="$HOME/.local/bin:$PATH"
```

### Linux

Use a recent NVIDIA Vulkan driver or AMD Mesa RADV on x64 Linux with glibc
2.35+ and libstdc++ with `GLIBCXX_3.4.30`. On Ubuntu 22.04+, install the
dependencies below, then run the [shell installer above](#mac).

```sh
sudo apt-get update
sudo apt-get install -y ca-certificates curl tar libvulkan1 libgomp1 ffmpeg
```

### Windows

Use x64 Windows 10 or 11 with a recent NVIDIA Vulkan driver. For video output,
install FFmpeg (`winget install Gyan.FFmpeg`) and open a new PowerShell window.

```powershell
$installer = Join-Path $env:TEMP 'vork-install.ps1'
Invoke-WebRequest -UseBasicParsing https://github.com/voyager-so/vork/releases/latest/download/install.ps1 -OutFile $installer
powershell -NoProfile -ExecutionPolicy Bypass -File $installer
$env:Path = "$env:LOCALAPPDATA\Programs\vork;$env:Path"
```

Use [npm for a project-local install](packages/create-vork/README.md).
Render without a local GPU on [vork cloud](https://voyager.so/vork/cloud).

## Paste this to your agent

> Run `vork init my-shot` and read `vork help`. Make a scene for my brief.
> Render a preview, open the image and revise the scene from what you see.
> Render at final quality when the shot is ready.

Run the same loop yourself.

```sh
vork init my-shot
cd my-shot
vork skills add
vork render scene.json --profile std/previs --out preview.png
# Open preview.png and revise scene.json.
vork render scene.json --profile std/final --out final.png
```

Start with `vork help` and use `vork help TOPIC --all` for the fields in a topic.
[Help topics](docs/help/index.md) · [Python and TypeScript](docs/help/sdk.md) ·
[Agent skill](skills/vork/SKILL.md) · [Examples](examples/)

## Licence

Source-available and free during the research preview. [Licence](LICENSE) ·
[Third-party notices](NOTICE). Example assets and renders retain their own licences.
