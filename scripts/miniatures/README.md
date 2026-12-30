# Baker for World 3D's tabletop models

```sh
uv run scripts/miniatures/bake.py SOURCES [village|town|book]...
```

Writes `examples/showcase_android/assets/worlds/`, about 15 seconds a world. The models are not in this repository. SOURCES must hold:

- `models/*.glb`: the Sketchfab models that [the credits](../../examples/showcase_android/assets/worlds/CREDITS.md) link, downloaded as
  GLB with 2K textures and renamed to `tavern`, `romano`, `ruins`, `fair`, `manor` (Stilized house), `doni` (Medieval
  house), `blacksmith`, `windmill`, `old_mill` (Medieval mill) and `book`.
- `textures/*.jpg`: the Poly Haven textures named there, 1K diffuse.
- `kit/`: the `glTF` folder of the Medieval Village MegaKit by Quaternius.

`kit.py` reads glTF and writes meshes, `land.py` makes terrain, paint and trees, `bake.py` lays out the worlds.
`examples/showcase/mini_world.blood` reads the result.

## Limits

- A mesh holds at most 65,535 vertices; `split` cuts larger ones. The app has 25 mesh and 9 texture slots for a world.
- Keep a world under about 210,000 triangles, all of which the shadow pass draws again.
- Water gets its depth from `*_bed.png`: red and green hold the height over the water, from -4 to 4.
- Walkers follow the roads, and `detour` leads them round whatever stands there.
- Add new sources to the credits, and to `WorldPlace.credit`, which the app shows. Use only CC0 or CC BY work.
