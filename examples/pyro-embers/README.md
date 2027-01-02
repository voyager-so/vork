# Pyro sparks and embers

Three film-quality scenes showing sparks and embers as `sim/particles` riding
`sim/smoke` fire plumes, using only the existing `source`/`force` hooks,
`field_stencil`, `collider`, published `<name>_points` attributes (`age`,
`temperature`, `velocity`), and a short post-step streak pass for fast sparks.

## Scenes

1. **Campfire** (`campfire.py`): sparse fire with Kirchhoff blackbody emission,
   rising embers born where flame/temperature is hot, carried by smoke velocity
   plus 3D curl turbulence, cooling via `std.color::blackbody`, and landing and
   cooling on the ground, stones and logs (`collider` `stick`).
2. **Forge** (`forge.py`): hammer impact sparks bursting off a
   glowing steel billet, bouncing off both the anvil and flagstone floor
   (`collider` `bounce`), drawn as 3-segment curved tapered streaks that bend
   around bounces, with a background coal hearth fire and rising hearth embers.
3. **Burning building** (`burning_building.py`): multi-window roaring flames and
   heavy smoke across a brick facade over a wet street, driving a wind-blown
   ember shower that cools across the night sky and extinguishes on surface
   contact (`collider` `die`).

## Render

```sh
python3 examples/pyro-embers/campfire.py /tmp/pyro-embers/campfire.json
vork render /tmp/pyro-embers/campfire.json --profile std/path --at 1.8 --out /tmp/pyro-embers/campfire_path.png
vork render /tmp/pyro-embers/campfire.json --profile std/final --at 1.8 --out /tmp/pyro-embers/campfire_final.png

python3 examples/pyro-embers/forge.py /tmp/pyro-embers/forge.json
vork render /tmp/pyro-embers/forge.json --profile std/path --at 1.0 --out /tmp/pyro-embers/forge_path.png
vork render /tmp/pyro-embers/forge.json --profile std/final --at 1.0 --out /tmp/pyro-embers/forge_final.png

python3 examples/pyro-embers/burning_building.py /tmp/pyro-embers/building.json
vork render /tmp/pyro-embers/building.json --profile std/path --at 2.0 --out /tmp/pyro-embers/building_path.png
vork render /tmp/pyro-embers/building.json --profile std/final --at 2.0 --out /tmp/pyro-embers/building_final.png
```
