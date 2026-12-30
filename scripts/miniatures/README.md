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

- A mesh holds at most 65,535 vertices; `split` cuts larger ones. The app has 21 mesh and 9 texture slots for a world.
- Keep a world under about 210,000 triangles, all of which the shadow pass draws again.
- Lit windows are `window` lines, which `mini_world.blood` draws as flickering panes after dark. The town and the book have
  panes to find them by; for a new house of the village, measure them on its walls and add them to `WINDOWS`.
- Boats are `float` lines and share a mesh. The water breaks along the first four.
- The `uv` of a water sheet is not a texture coordinate: the first number is the distance between its vertices, the second is
  1 at the cut edge, where the waves lie down to meet the painted side.
- Water gets its depth from `*_bed.png`: red and green hold the height over the water, from -4 to 4.
- Walkers follow the roads, and `detour` leads them round whatever stands there.
- Add new sources to the credits, and to `WorldPlace.credit`, which the app shows. Use only CC0 or CC BY work.
