# android-blood-game-kit

Reusable Blood (`0.0.28`) base layer for native Android (arm64 Vulkan 1.1) and macOS (Metal) 3D GPU games.

## Commands

- `just setup` — fetch Blood package dependencies
- `just check` — type- and ownership-check all workspace packages
- `just test` — run the C host tests in `scripts/tests` (`just test-host`) and the unit tests across `pkg/game_core`, `pkg/game_render`, `pkg/game_audio`, `pkg/game_hud`, `pkg/game_platform`, and `pkg/game_water`
- `just screenshots` — run the headless Metal screenshot harness (`examples/pile3d_headless`) writing PNG frames to `.tmp/screenshots/`
- `just shaders` — recompile `pkg/game_android/android/host/shaders/*.{vert,frag}` into `shaders_scene3d_spv.h` (requires `glslc`)
- `just run [GAME]` — launch the macOS desktop build (default: `pile3d`)
- `just build [GAME|ENV]` — cross-compile arm64 `.so` and build/sign `dist/<name>-arm64-v8a.apk` (compiles pinned `android-updater-kit` Java into `classes.dex` when `APP_MANIFEST_URL` is set)
- `just install [GAME] [SERIAL]` — build, install, and launch via ADB
- `blood-game-kit release <notes.md> [ENV|GAME]` — build signed APK and write its update manifest to `dist/`, named after `APP_MANIFEST_URL`, via `android-updater-kit`
- `just new-game <name> [label]` — scaffold a runnable cross-platform game under `examples/<name>{,_android,_mac}`
- `just install-cli` — install standalone `blood-game-kit` CLI (`~/.local/bin/blood-game-kit`) and shared assets link for external game repos
- `just clean` — remove `.tmp/` and `dist/`

## Package Boundaries

- Keep internal workspace dependencies as bare package names (`Dep { name: "game_core" }`, never relative `.Path`), because Blood `0.0.28` requires external Git dependencies to resolve transitive packages by locked name rather than path.
- Keep game logic in `examples/<game>/` pure Blood (`caps: []`) with zero C/Objective-C/JNI/platform dependencies.
- Keep all cross-platform 3D rendering, audio, host input, saves, assets, haptics, and sensor symbols behind `pkg/game_render`, `pkg/game_audio`, and `pkg/game_platform` (`extern service Scene3D`, `AudioOut`, `PlatformHost`).
- Any FFI symbol change in `pkg/game_render`, `pkg/game_audio`, or `pkg/game_platform` must be updated in **both** `pkg/game_android` (Vulkan 1.1 + AAudio + NDK/JNI) and `pkg/game_mac` (Metal + CoreAudio + Foundation).

## Rendering & Platform Contracts

- **Clip-space & winding parity:** `game_core.build_view_proj` flips `proj.y_axis.y` for Vulkan Y-down NDC; `pkg/game_mac/mac/scene3d_mac.m` negates `clip.y` in vertex shaders to restore Metal Y-up NDC. Both backends use `COUNTER_CLOCKWISE` front faces and identical `Scene3DCamera` / `Scene3DInstance` layouts.
- **Shaders:** When editing GLSL under `pkg/game_android/android/host/shaders/`, run `just shaders` and commit the regenerated `shaders_scene3d_spv.h`.
- **Water shading** lives once, in `water_shared.glsl`. `just shaders` copies it into `pkg/game_mac/mac/scene3d_water_msl.h`, where it must also compile as Metal: reach uniforms and textures only through the macros of `water_io.glsl`, and define a new one in `scene3d_mac.m` too. `pkg/game_water` repeats the shader's sums on the CPU: `Water.height_at` must match `w_height`, `surf_state` must match `w_surf` and `lap_height` must match `w_laps`, or floating bodies leave the surface. Water in a model takes `WaterLook.wave_scale`, since its waves are life-size otherwise. The rings round a `Hull` are the exception: they only shade, because a hull that rode on its own rings would rock itself.
- **Scene resolution:** `Scene3D.set_scale` sizes every target of the 3D scene; only the tone-mapping pass and the UI draw at the screen's size. In both hosts, take a pass's size from the scene's targets, never from the swapchain or the output image.
- **Forked UI host:** `pkg/game_android/android/host/` (except `scene3d_vk`, `pipeline_cache_vk`, `render_load.h`, `render_levels.h`, `game_host_ext`, `audio_android` and `platform_android`) and the `ui_*.h` headers are copies of Blood's `ui.android` and `ui` packages. When the Blood version changes, merge the upstream changes between both versions into them and launch an APK. A stale copy still builds but can read the UI's data in the wrong units.
- **Android safe areas:** `pkg/game_android/android/host/game_host_ext.c` queries real `WindowInsets` and `DisplayCutout` via JNI on window create/resize/focus/content-rect changes. Never hardcode status-bar clearance in games; read `game_android.safe_area()` on Android and `game_hud.SafeArea.desktop()` on macOS.
- **Android start and resume:** Never compile shaders, prepare textures, open an audio stream or wait for the GPU on the UI thread: Android offers to close an app that is busy for five seconds. Scene pipelines compile on worker threads through the on-disk cache, and the scene shows its backdrop until they are ready (`Scene3D.status()`). A lost window parks the renderer (`detach`/`attach`), it does not destroy it. After a lost GPU or a failed start the host tries again for as long as the window is open.
- **Mapped GPU memory is write-only:** Build vertices, instances and texture mips in ordinary memory and `memcpy` the result into a mapped buffer. Never read a mapped buffer back. Some phones map it uncached, where each read is many times slower; emulators and desktops do not show it.
- **Detail levels:** `render_levels.h` lists them; both hosts hold the same copy and must honour every cut, because the player can hold any level with `Scene3D.set_detail`. On Android `render_load.h` lowers the level when the GPU misses 60 fps, unless one is held. Add a costly effect to the levels, keep the lowest one looking like the same scene, and keep `DETAIL_FULL` equal to their number. Judge a change there by the passes' share of the frame: an idle desktop GPU lowers its clock, so its milliseconds mislead.
- **Opaque shaders:** Use no `discard`, not even in a branch that never runs. It turns off the GPU's hidden-surface removal. Draw the sky after the solid objects, so that it is shaded only where it shows.
- **Work per frame:** `step` functions run several times in a slow frame. Put work that does not need every step, such as `Water.drift`, after the loop.
- **Android lifecycle:** Pause AAudio on `APP_CMD_PAUSE`/`APP_CMD_LOST_FOCUS`/`APP_CMD_TERM_WINDOW`, resume on `APP_CMD_RESUME`/`APP_CMD_GAINED_FOCUS`, and clear host input state on focus loss or surface destruction.
- **Blood `0.0.28` syntax rules:** Struct field default values must be closed literals (no arithmetic expressions such as `1.0f32 / 60.0f32`).
- **Retina vs logical coordinates on macOS:** Render Metal offscreen frames at `sh.pixel_size()` (physical pixels) while sizing the UI layout and `v.image("bg3d", v.vp(), bg_image)` in logical points (`w.slab.v.vp()`).
- **In-app updates:** Every Android self-update integration uses `android-updater-kit` pinned by full commit SHA (Blood package in `blood/` + Java classes compiled into `classes.dex` by `bin/blood-game-kit` when `APP_MANIFEST_URL` is configured). Never reimplement update checking, downloading, decryption, patching, or installation.
- **Verification:** Verify visual or input changes on **both** macOS (`just run`) and Android (`just build` + emulator or device). Vulkan and Metal execute different backends, so one working does not prove the other.
