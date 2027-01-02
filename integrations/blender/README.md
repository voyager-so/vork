# vork for Blender

vork is a separate GPU renderer. This add-on puts vork in Blender’s Render Engine list.

This is an early version. Try one frame before rendering a whole animation.

![Dusk, a living room with a red sofa and a glowing lamp, rendered with vork from Blender](docs/dusk.png)

## What you need

Use Blender 5.2 LTS or 5.3 on one of these systems.

- An Apple Silicon Mac running macOS 15 or later
- Windows or Linux with a supported NVIDIA graphics card
- Linux with a supported AMD graphics card

Check the [card and driver requirements](docs/setup.md) before installing.

## Install

1. Download `vork_blender.zip` from [Releases](https://github.com/voyager-so/vork/releases). Leave it zipped.
2. Open **Edit → Preferences → Add-ons**. Open the menu at the top right and choose **Install from Disk**.
3. Select `vork_blender.zip` and make sure **vork** is enabled.
4. In **Render Properties**, set **Render Engine** to **vork**.
5. Click **Install vork for this user** and confirm the download of the matching version of vork. Watch the status bar for progress. If you already have that version, you can skip this step.

## Your first render

Open a scene with a camera and a light. Make sure **vork** is selected in Render Properties.
Click **Check vork scene** and review any warnings. Press **F12** to render.
Look at the lighting and materials before starting an animation.

## What works

Render stills and image sequences using Blender cameras, meshes, lights, materials
and baked simulations. Blender handles compositing, colour management and saving files.

## What may look different

- Smoke, fire and other volumes are approximate.
- Some procedural textures can look different. Bake them to images if the pattern matters.
- **Rendered** updates while editing and refines when you pause. See [colour and preview limits](vork_blender/VIEWPORT.md) before comparing with **F12**. Large scene edits can pause interaction during export.
- View layer material overrides and stereo rendering are unsupported.

## Where we tested

We tested installation, stills, a three-frame animation and removal with Blender 5.2.1 LTS and 5.3.0.

- On Mac (M2 Pro and M4) and Windows (NVIDIA T4), we rendered in the background without a Blender window.
- On Linux we used a Blender window with software rendering and tested **F12**, **Rendered** view and **Esc** to cancel.

## Remove the add-on

Switch to another render engine. In **Preferences → Add-ons**, disable **vork** and choose **Remove**.
The separate renderer stays installed. See [cleanup instructions](docs/cache.md) to remove it too.

## Report a problem

Open an [issue](https://github.com/voyager-so/vork/issues) with steps to reproduce the problem,
your operating system, graphics card, Blender and vork versions, and the [check.json report](docs/cache.md).
Include a small `.blend` file if you can. Remove private details before sharing.

## Licence

The add-on is GPL-3.0-or-later. The separate vork program is MIT OR Apache-2.0.

## More help

[Agents and Python](docs/agents.md) · [Rendering films](docs/films.md) · [Restarting an animation](docs/recovery.md) · [Cache folders](docs/cache.md) · [Maintainer checks](docs/maintainers.md)
