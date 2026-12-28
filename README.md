# blood-android-pile-3d

3D Pile physics toy running natively on Android (arm64) in [Blood](https://blood-lang.org).

## Architecture

- **3D rigid-body physics**: vendored `fletch_physics3d` (from [Fletch](https://github.com/jonathanperis/fletch) `v0.1.0-beta.14`, with a 2-line ownership update in `fletch_3d` for Blood `0.0.25`).
- **UI layout, menus, touch routing, and Android host**: Blood's first-party `ui`, `ui.tokens`, and `ui.android` zero-Java `NativeActivity` + Vulkan 1.1 + JNI text host.
- **3D GPU rendering**: lightweight instanced Vulkan 1.1 underlay pass (`app/android/host/scene3d_vk.c`) composited directly beneath Blood's UI render pass on the same swapchain image, with hardware depth testing, procedural unit box/sphere/capsule meshes, and a 1m/5m world-space floor grid.

## Commands

- `just setup` — fetch Blood package dependencies
- `just check` — type- and ownership-check the workspace
- `just build` — cross-compile arm64 `libpile3d.so` and package/sign `dist/blood-android-pile-3d-arm64-v8a.apk`
- `just install [SERIAL]` — build, install via ADB, and launch on a connected arm64 Android device
- `just clean` — remove `.tmp/` and `dist/`
