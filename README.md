# android-blood-game-kit

Reusable base layer for building native Android (arm64 Vulkan 1.1) and macOS (Metal) 3D GPU games in [Blood](https://blood-lang.org).

## Workspace Layout

| Package | Role |
| --- | --- |
| `pkg/game_core` | Pure-Blood (`caps: []`) fixed-timestep clock, deterministic RNG, orbit camera, Vulkan view-projection builder, screen-ray picking, palette/heat colors. |
| `pkg/game_render` | Platform-neutral 3D render/input FFI contract (`Scene3D`, `Scene3DCamera`, `Scene3DInstance`, `Scene3DVertex`, `HostInput`), procedural cylinder mesh builder, and Fletch `Mesh3D` converter. |
| `pkg/game_audio` | Pure-Blood 16-voice 48 kHz stereo DSP SFX mixer (`thud`, `pop`, `blast`, soft limiter) + `AudioOut` FFI contract. |
| `pkg/game_hud` | Reusable Blood UI overlays (`SafeArea`, top bar, sliders, segmented controls, toggle rows, tool dock). |
| `pkg/game_android` | Zero-Java Android `NativeActivity` host: Vulkan 1.1 instanced 3D underlay with 1024×1024 PCF directional shadows, custom meshes, 16 RGBA8 texture slots, real `WindowInsets`/`DisplayCutout` safe areas, two-finger pinch-to-zoom, gamepad/joystick polling, and dynamic AAudio (`libaaudio.so`) output. |
| `pkg/game_mac` | macOS desktop backend implementing the exact same `Scene3D`/`AudioOut`/`HostInput` FFI contracts via Metal offscreen 3D rendering + CoreAudio `AudioQueue`. |
| `examples/pile3d` | Reference 3D Pile physics game written in pure Blood (`caps: []`, zero platform code). |
| `examples/pile3d_android` | Thin Android entrypoint + `android.env` packaging manifest for `pile3d`. |
| `examples/pile3d_mac` | Thin macOS desktop runner for `pile3d`. |
| `vendor/fletch_*` | Vendored `fletch_physics3d`, `fletch_3d`, `fletch_2d`, and `fletch_core` (`v0.1.0-beta.14` with a 2-line ownership update in `fletch_3d` for Blood `0.0.25`). |

## Commands

- `just setup` — fetch Blood package dependencies
- `just check` — type- and ownership-check the full workspace
- `just test` — run pure-Blood unit tests (`game_core`, `game_render`, `game_audio`)
- `just shaders` — recompile GLSL 3D & shadow shaders into `pkg/game_android/android/host/shaders_scene3d_spv.h` via `glslc`
- `just run [GAME]` — build and launch the macOS desktop build (defaults to `pile3d`)
- `just build [GAME|ENV]` — cross-compile arm64 `.so`, package, align, and sign `dist/<name>-arm64-v8a.apk`
- `just install [GAME] [SERIAL]` — build, install via ADB, and launch on a connected arm64 Android device or emulator
- `just new-game <name> [label]` — scaffold a new cross-platform 3D game under `examples/<name>{,_android,_mac}`
- `just clean` — remove `.tmp/` and `dist/`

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
```

## Release Signing

Debug builds sign with `.state/debug.keystore` (generated on first use). To sign a release APK, set:

```sh
RELEASE_KEYSTORE=/path/to/release.keystore \
RELEASE_KEYSTORE_PASS=... \
RELEASE_KEY_ALIAS=... \
just build pile3d
```
