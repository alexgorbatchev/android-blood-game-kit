# android-blood-game-kit

Reusable base layer for building native Android (arm64 Vulkan 1.1) and macOS (Metal) 3D GPU games in [Blood](https://blood-lang.org).

## Workspace Layout

| Package | Role |
| --- | --- |
| `pkg/game_core` | Pure-Blood (`caps: []`) fixed-timestep clock, deterministic RNG, orbit / chase (`FollowCamera`) / 2D ortho (`OrthoCamera2D`) cameras, `ScreenShake`, `world_to_screen`, `ParticlePool`, `CalloutPool`, multi-touch `VirtualStick` & `ActionPad`, `Tween`/`Ease`/`SpringF32`, `TileMap` & `World2D` 2D physics, `TimeOfDay` / `AtmosphereSample` physical ephemeris & scattering, hierarchical `Skeleton` / `AnimClip` / `AnimPlayer` crossfade blending, `LevelData` parser, `CharacterController3D`, `TriggerWorld`, screen-ray picking, Nerd Stats, and palette/heat colors. |
| `pkg/game_render` | Platform-neutral 3D/2D render & input FFI contract (`Scene3D`, `Scene3DCamera`, `Scene3DAtmosphere`, `Scene3DInstance` with `uv_rect` & alpha blending, up to 4 dynamic `PointLight`s, 64 meshes / 32 textures / 2048 instances), `SpriteAtlas` / `SpriteAnim`, GLB/OBJ model loader, camera-shake builder, and procedural cylinder mesh builder. |
| `pkg/game_water` | Pure-Blood (`caps: []`) stylised water, ported from [Cozywater](https://github.com/LeanEntropy/cozywater) (MIT): `WaterLook` presets (`lake`, `pond`, `river`, `sea`), `Water` with the wave spectrum, surf, rain and `height_at` queries for floating things, `WaterMap` (depth, shore distance and current from any ground function), `WakeField` (interactive ripples, wakes and foam), `FoamMap` (surf foam that the water carries), `FoamTrail` (white water behind a fast boat), `Body` (waves that lap at posts and blocks), `Hull` (foam and rings round floating things), `Floater`, `WaterQuality` levels, and the `surface_mesh` / `ground_mesh` / `ground_strip` builders. |
| `pkg/game_audio` | Pure-Blood 16-voice 48 kHz stereo DSP SFX mixer (`thud`, `pop`, `blast`), PCM + IMA-ADPCM WAV (4:1) & QOA (5:1) codecs, low-RAM streaming `ImaAdpcmStream` & `QoaStream`, 3D `spatial_gain_pan`, resampled `ClipBank`, looping `MusicPlayer` with continuous audio-focus ducking, and `AudioOut` FFI contract. |
| `pkg/game_platform` | Pure-Blood atomic key-value `SaveStore` (+ snapshot serialization & CRC-32 `BackupBundle` hex/binary export/import), bundled asset & image loader (PNG/JPEG/BMP/GIF/WebP/TGA), raw multi-touch `poll_touches`, `LifecycleEvent` callbacks, persistent crash/diagnostic log capture, haptics (`HapticKind`), accelerometer/gyroscope `SensorState` + `tilt_xy`, Android Back interception, keep-screen-on, and continuous OS audio-focus ducking contract (`PlatformHost`). |
| `pkg/game_hud` | Reusable Blood UI overlays (`SafeArea`, foldable `ViewportClass` responsive helpers, top bar, sliders, segmented controls, toggle rows, tool dock, `virtual_controls` twin-stick overlay, `ToastQueue` / `toast_overlay`, `scroll_list`, `text_field`, `StringTable` i18n, Nerd Stats overlay, `android-updater-kit` update card, `ScreenFlow` title/pause/game-over modals, and projected `world_callouts`). |
| `pkg/game_android` | Android `NativeActivity` host: Vulkan 1.1 Cook-Torrance GGX PBR 3D underlay with procedural atmospheric skybox (Rayleigh/Mie sun, moon, twinkling stars, FBM clouds), live sky IBL reflections, aerial perspective fog, ACES filmic tone mapping + pseudo-bloom, 16-tap rotated Poisson PCF 2048×2048 shadows, CPU view-frustum culling, two-pass alpha blending, 4 dynamic point lights, 64 custom meshes, 32 RGBA8 texture slots, 2048 instances, real `WindowInsets`/`DisplayCutout` safe areas, raw multi-touch + two-finger pan/pinch + gamepad polling, dynamic AAudio (`libaaudio.so`), `PlatformHost`, layered adaptive launcher icons, and `android-updater-kit` Activity bridge. |
| `pkg/game_mac` | macOS desktop backend implementing the exact same `Scene3D`/`AudioOut`/`PlatformHost`/`HostInput` FFI contracts via Metal offscreen PBR 3D rendering (procedural atmospheric skybox, GGX BRDF + IBL, 16-tap PCF shadows, frustum culling, alpha blending, point lights, UV sub-rects), CoreAudio `AudioQueue`, atomic App Support saves, crash log persistence, lifecycle notifications, and keyboard-simulated tilt sensors. |
| `examples/pile3d` | Reference 3D Pile physics game written in pure Blood (`caps: []`, zero platform code) demonstrating saves, WAV assets, haptics, Back-to-pause modal, burst particles, screen shake, world callouts, Nerd Stats, and self-updates. |
| `examples/pile3d_headless` | Deterministic headless Metal screenshot runner (`just screenshots`) writing PNG frames directly via `image.png_encode` without opening a window. |
| `examples/pile3d_android` | Thin Android entrypoint + `android.env` packaging manifest for `pile3d`. |
| `examples/pile3d_mac` | Thin macOS desktop runner for `pile3d`. |
| `examples/showcase` | Unified 7-scene **Blood Kit Showcase** app (`Pile 3D`, `Tilt Roll`, `2D Ortho`, `Arena 2D`, `World 3D`, `Kit Lab`, `Water` with eleven water scenes) exercising every kit subsystem interactively, including three tabletop miniatures with walking settlers, hyper-realistic Time-of-Day PBR lighting (`Dawn`/`Noon`/`Golden`/`Night`), reflective chrome/gold materials, dusk lanterns, skeletal animation, level loading, trigger zones, streaming/3D spatial audio, CRC-32 save backups, scroll lists, text input, toasts, and i18n. |
| `examples/showcase_headless` | Deterministic headless Metal screenshot runner (`just screenshots showcase`) capturing all 7 Showcase scenes (including Golden Hour, Noon, and Midnight World 3D renders) into `.tmp/screenshots/`. Its binary takes `water [N...]` to render only the water scenes, or only those numbered. `8f30` is scene 8 thirty seconds into its film, `r` adds rain, `g` the golden hour, and `q0` to `q3` set the quality. `world golden 1.15 0.5 8 4 0.01` renders World 3D from that yaw, pitch and distance, four frames that turn by 0.01 each; `town:`, `book:` or `villa:` before the hour picks another place than the village. |
| `examples/showcase_android` | Thin Android entrypoint, `android.env`, and its own assets and a custom adaptive launcher icon overlay (`io.github.alexgorbatchev.bloodkitshowcase`) for `showcase`. |
| `examples/showcase_mac` | Thin macOS desktop runner for `showcase` (keys `1`–`7` switch scenes, `[` and `]` step through the water scenes, where `P` plays the film, `G` turns on the golden hour and `V` faces the boat ahead, `WASD` simulates tilt/movement, `J` jumps, `T`/`C` cycle Time-of-Day, `F`/`E` fire/dash). |
| `vendor/fletch_*` | Vendored `fletch_physics3d`, `fletch_3d`, `fletch_2d`, and `fletch_core` (`v0.1.0-beta.14` with a 2-line ownership update in `fletch_3d` and a `std.hash` CRC-32 call in `fletch_2d` for Blood `0.0.30`). |

## Commands

- `just setup` — fetch Blood package dependencies
- `just check` — type- and ownership-check the full workspace
- `just test` — run pure-Blood unit tests (`game_core`, `game_render`, `game_audio`, `game_hud`, `game_platform`, `game_water`)
- `just screenshots [GAME]` — render deterministic headless Metal 3D PNG frames (`pile3d` or `showcase`) into `.tmp/screenshots/` without opening a window
- `just shaders` — recompile the GLSL shaders into `pkg/game_android/android/host/shaders_scene3d_spv.h` via `glslc` and copy the shared water source into the Metal host
- `just run [GAME]` — build and launch the macOS desktop build (defaults to `pile3d`)
- `just build [GAME|ENV]` — cross-compile arm64 `.so`, package, align, and sign `dist/<name>-arm64-v8a.apk` (compiles `android-updater-kit` Java classes into `classes.dex` when `APP_MANIFEST_URL` is set)
- `just install [GAME] [SERIAL]` — build, install via ADB, and launch on a connected arm64 Android device or emulator
- `blood-game-kit release <notes.md> [ENV|GAME]` — build signed APK and generate its update manifest in `dist/`, named after `APP_MANIFEST_URL` (+ patches/encrypted assets), via `android-updater-kit`
- `just new-game <name> [label]` — scaffold a new cross-platform 3D game inside this repo under `examples/<name>{,_android,_mac}`
- `just install-cli` — install the standalone `blood-game-kit` CLI into `~/.local/bin` and link bundled assets into `~/.local/share/blood-game-kit`
- `just clean` — remove `.tmp/` and `dist/`

## Using the Kit in External Game Repositories

Install the CLI once from this checkout:

```sh
just install-cli
```

Then scaffold and build a completely separate game repo pinned to the kit's commit SHA via Blood Git dependencies:

```sh
blood-game-kit init ~/games/marble-run marble_run "Marble Run"
cd ~/games/marble-run
just setup
just check
just run
just build
just install
```

To upgrade an external game repo to a newer kit commit:

```sh
just upgrade            # pins to the local kit checkout's HEAD SHA
just upgrade <40-hex>   # pins to an explicit commit SHA
```

For offline or local kit testing without pushing to GitHub first, pass `--local` to `blood-game-kit init` (uses `file://` Git URLs with `BLOOD_PKG_ALLOW_LOCAL=1`). Otherwise `just setup` fetches the pinned kit commit directly from GitHub over HTTPS with no authentication required.

## Creating a New Game

```sh
just new-game marble_run "Marble Run"
just check
just run marble_run
just build marble_run
just install marble_run
```

Each Android target is configured by `examples/<name>_android/android.env`:

```sh
APP_ENTRY="marble_run_android.main"
APP_LIB="marble_run"
APP_PACKAGE="io.github.alexgorbatchev.marblerun"
APP_LABEL="Marble Run"
APP_VERSION="0.1.0"
APP_VERSION_CODE="1"
APP_OUT_NAME="marble-run"
APP_THEME="@style/GameKit"
APP_MANIFEST_URL="https://github.com/OWNER/REPO/releases/latest/download/update.json"
```

## Water

`examples/showcase/scene_water.blood` shows the whole path:

1. Build a `WaterMap` from the ground's height function and upload it with `Scene3D.upload_water_texture`. Upload `detail_texels()` once.
2. Draw `surface_mesh`, as wide as `Water.view_range`, with material `MAT_WATER_SURFACE` and the ground with `MAT_SHORE`, which adds wet sand, the running film and caustics.
3. Each frame, call `Water.step` for every fixed step, then `Water.drift` once with their total time. Upload the texels of its `field` and pass `Water.params()` to `Scene3D.set_water`.

`Water.height_at` returns the surface that the shader draws, so a `Floater` stays on it.

Optional parts:

- Set `Water.foam` to a `FoamMap` for surf foam that drifts with the water, and `Water.trail` to a `FoamTrail` for a fast boat. Upload their texels as `WATER_TEX_FOAM` and `WATER_TEX_TRAIL`.
- Push a `Body` for each post or block that waves should lap at.
- Each frame, set `Water.hulls` to one `Hull` for each floating thing, up to four, to draw foam and rings along its outline. `WakeField.move_body` leaves its wake.
- For a pool above or below 0, set `Water.level` and draw the surface at that height. The map, the field and `height_at` still count from the still water. `examples/showcase/world_water.blood` serves a fountain, its upper dish and the sea with one `Water`.
- Set `Water.live_reflections` when polished things on land should mirror what moves near them.
- For a scene that travels, call `Water.follow` and move `origin_x` / `origin_z` with the camera. Subtract that origin from everything you draw.
- `Water.quality` sets what the renderer spends on mirror image, refraction and foam. `Scene3D.set_scale` lowers the resolution of the 3D scene and leaves the interface sharp.

## Models From Files

`examples/showcase/mini_world.blood` loads the tabletop models of World 3D:

- `game_render.load_packed_mesh` reads a mesh of 12 bytes a vertex, which `scripts/miniatures/kit.py` writes. Upload it to a slot from `FIRST_CUSTOM_MESH` with `Scene3D.upload_mesh`, and its picture with `Scene3D.upload_texture`. Pictures of 256 by 256 or more get mipmaps.
- Load one picture or mesh a frame, so that opening a model never stalls the app.
- `Scene3D.set_lens(focus, strength)` blurs what is nearer or further than `focus` units from the camera, which makes a scene look small. Around 0.03 suits a tabletop; 0 turns it off. It stays set, so every scene must say what it wants.

[`scripts/miniatures`](scripts/miniatures/README.md) holds the baker, and [the credits](examples/showcase_android/assets/worlds/CREDITS.md) name the artists.

## Scene Detail

On Android the renderer lowers the resolution and detail of the 3D scene by itself while the GPU cannot keep 60 fps, and raises them again when it can. The interface stays sharp. To let the player decide:

- Keep a `game_render.DetailChoice` in the model and call `apply` once a frame. It passes the choice to `Scene3D.set_detail` and reads back the step in use.
- Draw `game_hud.detail_bar` over the scene. Its slider follows the renderer while "Auto" is on, and moving it holds that step, up to full detail.
- Store `saved()` with the settings and hand it to `restore` at the start.

A Mac draws every detail unless a step is held.

## In-App Updates

Set `APP_MANIFEST_URL` in `android.env` to enable self-updates via [`android-updater-kit`](https://github.com/alexgorbatchev/android-updater-kit). `blood-game-kit build` compiles the pinned updater Java classes into `classes.dex`, sets `android:hasCode="true"`, adds the required permissions and `MANIFEST_URL` meta-data, and packs `classes.dex` uncompressed alongside the native libraries. Call `game_android.start_updater()` on startup, poll `android_updater_kit.poll(...)` on tick, and render `game_hud.update_about_row` / `game_hud.update_card`.

## Release Signing

Debug builds sign with `.state/debug.keystore` (generated on first use). To sign a release APK, set:

```sh
RELEASE_KEYSTORE=/path/to/release.keystore \
RELEASE_KEYSTORE_PASS=... \
RELEASE_KEY_ALIAS=... \
just build pile3d
```

## Third-Party Code

The water and its demo scenes are ported from Cozywater by Ohad Barzilay (Civax) under the MIT License. See [LICENSES/cozywater.txt](LICENSES/cozywater.txt).
