LIMITS
Run vork setup to check the adapter. Supported: Apple Silicon Metal (macOS 15+),
recent NVIDIA Vulkan (Windows/Linux) and Linux AMD Vulkan with ray queries and storage buffer arrays
(tested: Mesa RADV, RDNA3). Intel GPUs are unsupported. CPU mode is opt-in below.
Install scripts for GitHub releases: install.sh for macOS/Linux and install.ps1
for Windows x64.
See README.md (Install).

Device-limit errors name the failing resource, limit and remedy.
<!-- generated-limits:start -->
Scene JSON allows up to 2127 nested arrays and objects. This supports node hierarchies 1000 levels deep.
The audio mixer accepts windows up to 3600 seconds.
<!-- generated-limits:end -->

Canvas nodes support transform, bounds and screen. Canvas text and paths support size and length.
A canvas inside a canvas cannot set viewBox or preserveAspectRatio.
Canvas frames with more than 335,544 ordered items use additional depth passes.

Volume carriers, world media and fog transport limits: vork help fog.
Use one environment light; combine contributions in one program or precomposite maps.

For indirect-light omissions and profile budgets see vork help profiles.
std/path still has finite depth, adaptive sampling and denoising. It clamps each
indirect contribution to mean absolute RGB 10 by uniform RGB scaling; direct
contributions are unclamped. The clamp matches Cycles’ brightness measure and preserves
hue, but bright indirect light can lose energy.
Path transport refuses `render.root` and reachable `image.render.root` subtree
renders on every device, including CPU Vulkan. For a subtree render without
physical-aperture depth of field, disable depth of field (`use_dof:false`) and
use a raster profile such as `--profile std/final`. To render the selected
content with physical-aperture depth of field, put it in a separate scene and
render with `--profile std/path` without `root`. Computed attributes and their
time/seek updates do not have a separate CPU restriction.
Non-finite camera/light samples mark affected pixels magenta. Output metadata
records the count and up to 32 coordinates per rendered view per frame.
Final's rough glass shadows follow straight connections: roughness does not spread
transmitted shadows, light off-axis receivers, or test scattered-direction blockers.

On Apple Silicon, solid glass and heavy interiors can abort with code 4
("Impacting Interactivity"). Retry, use geometry_thin_walled:true for thin panes,
or try std/path or a supported NVIDIA/AMD GPU. Path is slower and can also fail; lower resolution is not a reliable fix.
Dense imported transmission is unqualified on Metal; test the full shot before
batching. Dense std/final transparency can lose the device even at low resolution.

A scene that draws meshes or imported models can bind a limited number of distinct
attribute names across all its materials. Apple Silicon Metal fits 17. On Vulkan the
device's vertex-input and inter-stage limits decide; the refusal states the device's
limit and how many names it fits. A Gaussian capture binds 1, 4, 9 or 16 names at SH
degree 0 to 3, so a degree-3 capture beside meshes leaves one more name on Metal. A
scene of Gaussian captures alone has no such ceiling. Bind fewer distinct names.

Large point scenes and working buffers can exceed a device's per-buffer binding
limit even when total free VRAM is sufficient. Follow the error's resolution/profile
advice or simplify scene buffers. Scene import support does not guarantee rendering
at any size.

vork setup warms the std/final starter and shared path shaders. Path renders use the staged engine and
compile missing shader units on first use. Later renders reuse cached units.
Required GPU/tool checks fail on error or timeout. Shader warmup failures,
including driver compiler crashes, exit 4 and report the adapter and driver.
Default hardware warmup can defer compilation at its 10-minute time limit and
still exit successfully. Reruns keep completed cache entries. --skip-warmup checks
only. --all warms bundled programs/profiles and built-in descriptors with no
shader time limit.

Hair displacement and lit stages are ignored with a warning. Curved propagation
needs path transport (raster refuses it); motion channels are zero with a warning,
while sampled shutter blur remains available. Path-only features: vork help profiles.

Unsupported geometry effects refuse with the node and an authoring alternative.
Approximate effects can warn and render.
Spatial legacy environments evaluate at the origin. Unsupported light masks warn
and are ignored. Environments sampling render images use the light colour. Check
WARNING: REQUESTED EFFECT DROPPED and the structured warnings in meta.json and
SDK results; see vork help outputs.

The `subsurface_walk_cap` warning reports how many subsurface walks reached
the 4096-segment limit with residual weight. Their remaining transport was
approximated or discarded. The render receipt includes the affected walk count,
total walk count, and affected fraction across the render.

## Opt-in CPU rendering

On Linux, install recent Mesa Vulkan drivers (`mesa-vulkan-drivers` on
Debian/Ubuntu; `mesa-vulkan-drivers` or `vulkan-swrast` elsewhere), then run
`vork setup --gpu cpu` (or `VORK_GPU=cpu vork setup`) and `VORK_GPU=cpu vork render scene.json --out frame.png`.
CPU Vulkan needs ray queries and storage buffer arrays. It is slow and opt-in.
Setup warms the default starter without a shader time limit. First compile can
take minutes. The driver pipeline cache is disabled to avoid a lavapipe compiler crash; portable shaders and Mesa
disk caching can help later runs.

macOS requires Apple Silicon; CPU mode is unavailable through Metal. Windows
requires a Vulkan loader and a recent Mesa lavapipe driver with its ICD manifest;
CPU rendering there has not been qualified.
