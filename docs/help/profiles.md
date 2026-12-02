PROFILES
Choose with --profile; profile settings are separate from scene content.

Profile     Speed       Use                         Main omissions
std/previs  fastest     framing and direct light    low-budget emissive lighting
std/draft   quick       lighting previews           approximate GI, 4 samples
std/final   moderate    delivery (default)          approximate GI, 8 samples
std/path    slowest     interiors, glass, caustics  finite depth/budget, 64 samples

Resolution leaves the per-pixel budget unchanged.

Previs omits general indirect bounces and uses central-emitter hard shadows.
Broad-light highlights can narrow/change brightness and ray-camera effects can
be grainy. Judge lighting with final or path.
In std/previs, scalar std/openpbr geometry_opacity and alpha_cutoff use each
material's raster coverage, retaining direct lighting and visible emission. Sampled coverage can make colour and outline-driving depth, normals and AOVs noisy at low sample counts. Bindings
or animation of either input, and opacity combined with transmission, need
path transport (below).
Raster previs uses analytic lights and approximate environment lighting. Emissive lighting
uses low-sample raster rays and warns of noisy or incomplete indirect light,
reflections and transmission. Proven unlit displays and null thin transmission
need no warning. Emissive previs uses fast GPU denoising when available; --set denoise=false
keeps the raw estimate.
Glass and water retain final’s raster transport.
Previs, draft and final refuse path-only features during installation, with a
diagnostic naming the affected objects. Features identified from the scene alone
are refused before program compilation. Others require program analysis.
Use vork check with the same profile to check admission without a GPU.
Render these scenes with --profile std/path:
- physical hair (std/hair), fog and other participating media, Gaussian splats
- lights with an image or IES profile; shadow catchers and holdouts
- curved propagation; cameras without a projective calibration, or with sensor,
  spectral or ray-weight programs; physical apertures (DOF) in reachable draft and final views
- wavelength-dependent materials selected by geometry bindings, and computed
  meshes under retained indirect probes
Draft and final use scene-ray indirect lighting.
Final's approximate GI can omit bounced paths such as camera → diffuse → glossy → light.
A custom surface material selects the older one-hit GI for the whole scene.
More samples cannot recover omitted paths; choose --profile std/path for full bounce lighting.
Path budget is independent of denoise.
Previs, draft and final use a cheaper implicit-field boundary test; exact zero
faces, edges and tangencies can differ. Use path to judge those shapes.
Draft, final and path denoise with bundled OIDN by default. --set denoise=false uses the profile
reconstruction (raw path samples for path); --set seed=42 makes sampling repeatable with
unchanged evaluated scene inputs, frame identity, render settings and backend.
Compare on the same machine and build. Reauthoring a pose can change its float
transform; other GPUs/drivers can change numeric results.
<!-- generated-limits:start -->
--set samples=N overrides the budget (1..4096); more samples reduce noise at a time cost.
<!-- generated-limits:end -->
Small text, thin geometry and subpixel bevel highlights can need extra camera samples;
see vork help geometry for the spatial sampling limits.
When the bundled draft or final profile cannot open a fast GPU denoiser, it
announces the fallback and renders 16 or 32 samples, respectively, without
denoising. An explicit sample count still applies. --set denoise=true requests
OIDN even if it must run on the CPU.
See vork help limits for lighting approximations and scene-size limits.
<!-- all -->
PROFILE FILE REFERENCE
Profile files require version and level, with optional description and settings.
Bundled profiles use version 1.
Levels: 0 = std/draft, 1 = std/final, 2 = std/path, 3 = std/previs.
Custom level-2 profiles without settings.samples use 64, independent of denoise.
Adaptive path sampling stops converged pixels early; AOVs and catchers use the full budget.
Camera optics and render.motion_blur belong to the scene.
