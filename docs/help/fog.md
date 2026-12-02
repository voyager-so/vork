FOG AND VOLUMES
Author a Slang program with MediumCoefficients medium(MediumContext, Inputs).
Bind its material to light.medium on the single environment light for world fog,
or to a closed triangle mesh or volume grid for finite fog, smoke or fire.
Carriers need no surface stage. Bindings: vork help programs --all.
For fog beside an authored surface, bind a medium-only material to a static
closed mesh and the surface material to a separate mesh.
  vork render examples/recipes/fog-and-surface.json --profile std/path --out fog.png

MediumCoefficients fields all default to zero:
  absorption: float3, nonnegative finite extinction per world metre.
  scattering: float3, nonnegative finite scattering per world metre.
  emission: float3, nonnegative finite scene-linear Rec.709 radiance added per world metre;
    independent of extinction, not surface emission_luminance in cd/m².
  anisotropy: float, finite, strictly (-1,1); Henyey–Greenstein phase,
    positive forward, zero isotropic, negative backward.
Extinction = absorption + scattering. Invalid values refuse.
MediumContext supplies position (carrier-local; world for the environment),
world_position (metres), time (seconds), wavelength (nm; zero in RGB).
Node scaling changes carrier bounds, not coefficient units.
For finite carriers, the extinction proof supports arithmetic, squares and
even integer powers, floor, abs, sqrt, exp, exp2, sin, cos, min, max, clamp, and
saturate. A clamp with finite limits can bound an otherwise unknown input.
Animated numeric inputs use bounds over the render and shutter interval,
including overshoot from cubic keyframe tangents.

Finite carriers admit bounded spatial coefficient programs; world fog admits
constant or certified exponential-height absorption/scattering. Height extinction
has the form coefficient * exp(-falloff * (world_position.y - base_height)),
with base_height in metres and falloff in inverse metres; emission stays constant.
Keep zero channels zero even on exponential overflow. Nonfinite positive
coefficients refuse the image. Admission requires provable coefficient bounds and
bounded work. Arbitrary world density, image/geometry inputs, unprovable loops and
combined surface/medium programs refuse. FloatGrid and VectorGrid inputs (import std.grid; sample_grid) read a
dense buffer or a .vdb/.nvdb grid; extinction is bounded by the grid's stored range.
A geometry with topology: volume is a carrier bounded by its grids. Program Inputs initializers define authored input defaults.

World segments end at mathematical infinity. Positive constant extinction closes
the world; uniform nonemitting fog cannot receive light from infinity.
Height fog can have finite optical depth toward the sky. A zero-extinction
emitting channel at infinity is refused, as is an unrepresentable collision position.
Independent carriers and world fog add, including inside glass; a vacuum carrier
cannot subtract fog. Glass priority selects solid IOR/absorption, not independent fog.

Fog needs path transport (--profile std/path) for shots and captures; previs,
draft and final refuse it at install, naming the fog. No raster fallback yet. Builtin OpenPBR (including
glass and subsurface) and authored surface programs can coexist with fog, implicit
geometry and curved propagation, including world fog. Deformed carriers and finite-fog
subtree renders refuse. Fog samples free flights with compensated Russian roulette.
Long fog paths run to completion. If a fog interval cannot advance, the frame sidecar records the affected pixel and increments `terminated_medium_paths`.
Attachment field: vork help field light.medium.
For fog over a shadow catcher or haze already in the photograph, see `vork help field node.is_shadow_catcher`.
