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

**vork is the 3D, VFX and motion graphics engine for AI agents.** Describe a
shot to Claude Code or any other coding agent. The agent writes the scene as
code, renders a preview on your GPU, looks at the frame and fixes it. The output
is rendered from code, not AI video.

**On NVIDIA L4 GPUs, vork rendered seven 1080p movies 1.1–2.3× faster than Blender EEVEE and exported twelve 1080p 2D clips 2.4–14.8× faster than Remotion and 3.2–13.3× faster than HyperFrames.**

Against each competitor’s fastest measured settings, vork exported fastest on 9 of 12 clips on NVIDIA L4 and 11 of 12 on Apple M4. [2D benchmark](benchmarks/vs-2d/README.md#fastest-measured-settings).

- [Seven movies vs Blender EEVEE](benchmarks/vs-eevee/README.md)
- [Million-bird skim timings and Blender projections](benchmarks/birds/README.md)
- [2D exports vs Remotion, HyperFrames and fframes](benchmarks/vs-2d/README.md)

## Use vork in Blender

Choose vork as your render engine in Blender 5.2 LTS or 5.3 for stills and image sequences.
This is an early version. Try one frame before rendering a film.

![Dusk, rendered with vork from Blender](integrations/blender/docs/dusk.png)

1. Download [vork_blender.zip](https://github.com/voyager-so/vork/releases/latest/download/vork_blender.zip) and leave it zipped.
2. In **Edit → Preferences → Add-ons**, choose **Install from Disk**, select the ZIP and enable **vork**.
3. In **Render Properties**, choose **vork** as the render engine and click **Install vork for this user**.

[Requirements, first render and limitations](integrations/blender/)

## Why vork

- **Built for the agent loop.** The agent writes the scene, renders, looks at
  the frame and fixes it. A kept-alive session (`vork session`, or the Python
  and TypeScript SDKs) re-renders most edits without reinstalling the scene.
  `vork help` is written for agents, and refusals name the fix.
- **Code, not AI video.** Every frame comes from a scene file you can read,
  diff, version and re-render. Change one light and only that light
  changes.
- **One engine for 3D, VFX and motion graphics.** Full path tracing
  (`std/path`), a fast ray-traced final look (`std/final`), 2D titles, charts
  and captions, rigid bodies, fluids, fire and smoke, terrain, rigging and
  solid modelling, with glTF and USD import.
- **Physically based light.** Spectral rendering splits light through glass
  into its colours, and thin films show interference colours, from the
  material values alone.
- **Fast on your own GPU.** Apple Silicon Macs, and Linux or Windows with a
  recent GPU. On an NVIDIA L4, vork beat Blender EEVEE on every movie and
  Remotion and HyperFrames on all twelve clips of our
  [2D benchmark](benchmarks/vs-2d/README.md). No GPU? Use
  [vork cloud](https://voyager.so/cloud/vork).

## Get started

Paste this into your agent:

> Install vork with `curl -fsSL https://vork.world/install | sh` (on Windows, in
> PowerShell: `irm https://vork.world/install.ps1 | iex`). If `vork` is not found
> afterwards, use the full path the installer printed. Then run
> `vork init my-shot` and read `vork help`. Make this shot: **[describe your shot, for example: a glass chess piece on a
> marble table, slow orbit]**.
> Render a preview, open the image and revise the scene from what you see. Render
> at final quality when the shot is ready. If setup reports that this GPU is not
> supported, stop and tell me about vork cloud (https://voyager.so/cloud/vork).

Runs on Mac (Apple Silicon), on Linux with a recent NVIDIA or AMD GPU, and on
Windows with a recent NVIDIA GPU. No GPU? Render on
[vork cloud](https://voyager.so/cloud/vork).
[Install by hand](#install) · [Hardware and setup details](docs/help/limits.md)

## 3D and VFX

https://github.com/user-attachments/assets/03cfa020-be40-483a-89af-1ef77467b7a0

After setup and a still warmup, one NVIDIA L4 rendered the 192-frame, 1080p million-bird skim in **92 seconds** with four-sample std/final, ray-traced lighting, OIDN and an instantaneous shutter. [Benchmark](benchmarks/birds/README.md) · [More scenes](https://github.com/voyager-so/vork-examples)

## 2D motion graphics

Animate charts and titles, time captions to footage, and composite text, shapes
and video. **Tide** uses Slang to paint moving waves inside letter outlines.

Try the bundled lower third with `vork help examples`.

## Install

The installer adds vork to your PATH and runs `vork setup` to check your GPU and
warm the final starter and shared path engine. New scenes can need additional
compilation. Open a new terminal afterwards. Vulkan GPUs need ray queries and
storage buffer arrays. Archives and checksums are on
[GitHub Releases](https://github.com/voyager-so/vork/releases).
[Hardware and setup details](docs/help/limits.md)

### Mac and Linux

```sh
curl -fsSL https://vork.world/install | sh
```

Mac needs Apple Silicon and macOS 15 or later. Linux needs x64, glibc 2.35+ and
libstdc++ with `GLIBCXX_3.4.30`, and a recent NVIDIA Vulkan driver or AMD Mesa
RADV. On Ubuntu 22.04+, install the dependencies first:

```sh
sudo apt-get update
sudo apt-get install -y ca-certificates curl tar libvulkan1 libgomp1 ffmpeg
```

### Windows

Use x64 Windows 10 or 11 with a recent NVIDIA Vulkan driver. In PowerShell:

```powershell
irm https://vork.world/install.ps1 | iex
```

For video output, install FFmpeg (`winget install Gyan.FFmpeg`) and open a new
PowerShell window.

### Agent skill

Install the bundled skill from your project directory.

```sh
vork skills add
```

Use [npm for a project-local install](packages/create-vork/README.md).
Render without a local GPU on [vork cloud](https://voyager.so/cloud/vork).

## Run the loop yourself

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
[Agent skill](skills/vork/SKILL.md) · [More examples](https://github.com/voyager-so/vork-examples)

## Licence

The [Blender add-on](integrations/blender/) is GPL-3.0-or-later. The engine is available under MIT OR Apache-2.0. [Licence](LICENSE) ·
[Third-party notices](NOTICE). Example assets and renders retain their own licences.
