#!/usr/bin/env bash
set -euo pipefail

name="${1:-}"
label="${2:-}"

if [[ -z "$name" ]]; then
    echo "usage: bash scripts/new-game.sh <snake_case_name> [Display Label]" >&2
    exit 1
fi

if [[ ! "$name" =~ ^[a-z][a-z0-9_]*$ ]]; then
    echo "error: game name must match ^[a-z][a-z0-9_]*\$ (got '$name')" >&2
    exit 1
fi

if [[ -z "$label" ]]; then
    label=$(python3 -c 'import sys; print(" ".join(w.capitalize() for w in sys.argv[1].split("_")))' "$name")
fi

pkg_id="io.github.alexgorbatchev.${name//_/}"
out_name="${name//_/-}"

for d in "examples/${name}" "examples/${name}_android" "examples/${name}_mac"; do
    if [[ -e "$d" ]]; then
        echo "error: $d already exists" >&2
        exit 1
    fi
done

mkdir -p "examples/${name}" "examples/${name}_android/res/drawable" "examples/${name}_mac"

cat > "examples/${name}/package.blood" <<EOF
Package {
    name: "${name}"
    version: "0.1.0"
    caps: []
    test_caps: []
    deps: [
        Dep { name: "math", source: .Blood },
        Dep {
            name: "ui"
            source: .Blood
            allow_ffi: true
            allow_callbacks: ["blood_ui_live_relayout_cb"]
        },
        Dep { name: "ui.tokens", source: .Blood },
        Dep { name: "game_core" },
        Dep { name: "game_render", allow_ffi: true },
        Dep { name: "game_audio", allow_ffi: true },
        Dep { name: "game_hud" },
        Dep { name: "game_platform", allow_ffi: true },
        Dep { name: "fletch_physics3d" },
    ]
}
EOF

cat > "examples/${name}/${name}.blood" <<EOF
namespace ${name}

const MAX_BODIES: u64 = 160u64
const MESH_CYLINDER: u32 = game_render.FIRST_CUSTOM_MESH
const SAVE_SLOT: str = "${name}_prefs"

@derive(Copy)
pub struct BodyRec {
    pub id: fletch_physics3d.Body3DId
    pub shape: u32
    pub scale: math.Vec3
    pub color_slot: u32
}

@derive(Copy)
pub enum Msg {
    TogglePause,
    Resume,
    Reset,
    GoTitle,
    ToggleMenu,
    ToggleShadows,
    ToggleSound,
    DropMore,
    TriggerBack,
    PtrDown { x: f32, y: f32 },
    PtrMove { x: f32, y: f32 },
    PtrUp,
    ZoomDelta(f32),
}

pub struct Model {
    pub world: fletch_physics3d.PhysicsWorld3D
    pub recs: Vec<BodyRec>
    pub insts: Vec<game_render.Scene3DInstance>
    pub mixer: game_audio.SfxMixer
    pub audio_buf: Vec<f32>
    pub audio_started: bool = false
    pub dice: game_core.Dice = game_core.Dice {}
    pub clock: game_core.FixedClock = game_core.FixedClock { fixed_dt: 0.016666668f32, pace: 1.0f32 }
    pub orbit: game_core.Orbit = game_core.Orbit {}
    pub zoom: f32 = 1.0f32
    pub vp_w: f32 = 430.0f32
    pub vp_h: f32 = 860.0f32
    pub safe_area: game_hud.SafeArea = game_hud.SafeArea {}
    pub flow: game_hud.ScreenFlow = game_hud.ScreenFlow.new(.Playing)
    pub menu_open: bool = false
    pub shadows: bool = true
    pub dragging: bool = false
    pub drag_x: f32 = 0.0f32
    pub drag_y: f32 = 0.0f32
    pub mesh_uploaded: bool = false
    pub platform_ready: bool = false
    pub prefs_dirty: bool = false
    pub last_keep_screen_on: bool = false
    pub last_back_intercept: bool = false
    pub prev_buttons: u32 = 0u32
    pub spawn_seq: u32 = 0u32
}

pub fn Model.new(safe_area: game_hud.SafeArea) -> Model {
    let m = Model {
        world: fletch_physics3d.PhysicsWorld3D.new(math.Vec3.new(0.0f32, -9.8f32, 0.0f32), MAX_BODIES, 4096u64),
        recs: Vec.with_capacity(MAX_BODIES),
        insts: Vec.with_capacity(MAX_BODIES + 1u64),
        mixer: game_audio.SfxMixer.new(),
        audio_buf: Vec.filled(4096u64, 0.0f32),
        dice: game_core.Dice.seeded(0x4741_4D45u32),
        safe_area,
    }
    rebuild(mut m)
    move m
}

pub fn Model.is_paused(m: Model) -> bool {
    !(m.flow.current is .Playing)
}

fn load_prefs(mut m: Model) needs { game_platform.PlatformHost } {
    let store = game_platform.SaveStore.load(SAVE_SLOT)
    if store.get_bool("shadows") is .Some(v) { m.shadows = v }
    if store.get_bool("muted") is .Some(v) { m.mixer.muted = v }
}

fn save_prefs(m: Model) needs { game_platform.PlatformHost } {
    let store = game_platform.SaveStore.new()
    store.set_bool("shadows", m.shadows)
    store.set_bool("muted", m.mixer.muted)
    let _ = store.save(SAVE_SLOT)
}

fn handle_back(mut m: Model) needs { game_platform.PlatformHost } {
    if m.menu_open {
        m.menu_open = false
        game_platform.haptic(.Tap, 0.5f32)
        return
    }
    if m.flow.handle_back() {
        game_platform.haptic(.Tap, 0.5f32)
    }
}

pub fn sync_platform(mut m: Model) needs { game_platform.PlatformHost } {
    let want_awake = m.flow.current is .Playing
    let want_back = !(m.flow.current is .Title) || m.menu_open
    if !m.platform_ready {
        m.platform_ready = true
        load_prefs(mut m)
        m.last_keep_screen_on = want_awake
        game_platform.set_keep_screen_on(want_awake)
        m.last_back_intercept = want_back
        game_platform.set_back_intercept(want_back)
    }
    if m.prefs_dirty {
        m.prefs_dirty = false
        save_prefs(m)
    }
    if want_awake != m.last_keep_screen_on {
        m.last_keep_screen_on = want_awake
        game_platform.set_keep_screen_on(want_awake)
    }
    if want_back != m.last_back_intercept {
        m.last_back_intercept = want_back
        game_platform.set_back_intercept(want_back)
    }
    if game_platform.poll_back_pressed() {
        handle_back(mut m)
    }
}

fn spawn_body(mut m: Model, pos: math.Vec3) {
    if m.recs.len() >= MAX_BODIES { return }
    let k = m.spawn_seq
    m.spawn_seq += 1u32
    let size = 0.36f32 + m.dice.unit() * 0.18f32
    let pick = k % 3u32
    if pick == 0u32 {
        let he = math.Vec3.new(size, size * 0.85f32, size * 0.9f32)
        let def = fletch_physics3d.Body3DDef.box_dyn(pos, he, 1.2f32)
        def.restitution = 0.3f32
        def.friction = 0.65f32
        let id = m.world.spawn(def)
        m.recs.push(BodyRec { id, shape: game_render.SHAPE_BOX, scale: he, color_slot: k })
        return
    }
    if pick == 1u32 {
        let def = fletch_physics3d.Body3DDef.sphere(pos, size, 1.0f32)
        def.restitution = 0.4f32
        def.friction = 0.6f32
        let id = m.world.spawn(def)
        m.recs.push(BodyRec { id, shape: game_render.SHAPE_SPHERE, scale: math.Vec3.new(size, size, size), color_slot: k })
        return
    }
    let rad = size * 0.85f32
    let hh = size * 0.75f32
    let def = fletch_physics3d.Body3DDef.cylinder(pos, rad, hh, 1.15f32)
    def.restitution = 0.3f32
    def.friction = 0.65f32
    let id = m.world.spawn(def)
    m.recs.push(BodyRec { id, shape: MESH_CYLINDER, scale: math.Vec3.new(rad, hh, rad), color_slot: k })
}

pub fn rebuild(mut m: Model) {
    m.world.clear()
    m.recs.clear()
    m.world.set_gravity(math.Vec3.new(0.0f32, -9.8f32, 0.0f32))
    m.world.set_sleep_enabled(true)
    m.world.set_tgs_solver_enabled(true)

    let floor_def = fletch_physics3d.Body3DDef.static_box(
        math.Vec3.new(0.0f32, -0.5f32, 0.0f32),
        math.Vec3.new(12.0f32, 0.5f32, 12.0f32),
    )
    floor_def.restitution = 0.25f32
    floor_def.friction = 0.75f32
    let _ = m.world.spawn(floor_def)

    for i in 0u32..24u32 {
        let x = m.dice.spread(2.2f32)
        let y = 1.2f32 + i.to_f32() * 0.52f32
        let z = m.dice.spread(2.2f32)
        spawn_body(mut m, math.Vec3.new(x, y, z))
    }
}

pub fn apply_host_input(mut m: Model, hin: game_render.HostInput) needs { game_platform.PlatformHost } {
    if hin.pan_x.abs() > 0.01f32 || hin.pan_y.abs() > 0.01f32 {
        m.orbit.pan(hin.pan_x, hin.pan_y, m.zoom)
        m.dragging = false
    }
    if (hin.pinch_scale - 1.0f32).abs() > 0.001f32 {
        m.zoom = game_core.clamp_zoom(m.zoom * hin.pinch_scale)
        m.dragging = false
    }
    if hin.right_x.abs() > 0.01f32 || hin.right_y.abs() > 0.01f32 {
        m.orbit.turn(hin.right_x * 6.0f32, hin.right_y * 6.0f32)
    }
    let rising = hin.buttons & (~m.prev_buttons)
    m.prev_buttons = hin.buttons
    if (rising & game_render.BTN_A) != 0u32 {
        for _ in 0u32..6u32 {
            spawn_body(mut m, math.Vec3.new(m.dice.spread(2.0f32), 6.0f32 + m.dice.unit() * 2.0f32, m.dice.spread(2.0f32)))
        }
        m.mixer.trigger_pop(1.0f32)
        game_platform.haptic(.Light, 0.7f32)
    }
    if (rising & game_render.BTN_START) != 0u32 {
        m.flow.toggle_pause()
        game_platform.haptic(.Tap, 0.5f32)
    }
}

pub fn step_physics(mut m: Model, now_ns: u64) {
    let steps = m.clock.advance(now_ns, m.is_paused())
    for _ in 0u32..steps {
        let _ = m.world.step(m.clock.fixed_dt, 4u32)
    }
}

pub fn pump_audio(mut m: Model) needs { game_audio.AudioOut } {
    if !m.audio_started {
        let _ = game_audio.AudioOut.start(game_audio.SAMPLE_RATE)
        m.audio_started = true
    }
    let target_q: u32 = 2400u32
    let queued = game_audio.AudioOut.queued_frames()
    if queued < target_q {
        let need = (target_q - queued).to_u64()
        let chunk = if need > 2048u64 { 2048u64 } else { need }
        m.mixer.render_stereo(mut m.audio_buf.view_of_mut(), chunk)
        let slice = m.audio_buf.view_of()
        let _ = game_audio.AudioOut.push(slice[0u64..(chunk * 2u64)])
    }
}

pub fn upload_scene(mut m: Model) needs { game_render.Scene3D } {
    if !m.mesh_uploaded {
        let (verts, inds) = game_render.build_cylinder_mesh(20u32)
        let _ = game_render.Scene3D.upload_mesh(MESH_CYLINDER, verts.view_of(), inds.view_of())
        m.mesh_uploaded = true
    }
    m.insts.clear()
    m.insts.push(game_render.Scene3DInstance {
        pos: [0.0f32, -0.5f32, 0.0f32],
        shape: game_render.SHAPE_BOX | game_render.FLAG_FLOOR_GRID,
        quat: [0.0f32, 0.0f32, 0.0f32, 1.0f32],
        scale: [12.0f32, 0.5f32, 12.0f32],
        color_rgba: game_core.rgba_from_rgb(0x3a4455u32),
        material: [0.85f32, 0.0f32, 0.0f32, 1.0f32],
    })
    let mat = game_render.default_material()
    for rec in m.recs {
        if m.world.position(rec.id) is .Some(pos) {
            if m.world.rotation(rec.id) is .Some(rot) {
                let rgb = game_core.palette_rgb(rec.color_slot)
                m.insts.push(game_render.Scene3DInstance {
                    pos: [pos.x, pos.y, pos.z],
                    shape: rec.shape | game_render.FLAG_CAST_SHADOW,
                    quat: [rot.x, rot.y, rot.z, rot.w],
                    scale: [rec.scale.x, rec.scale.y, rec.scale.z],
                    color_rgba: game_core.rgba_from_rgb(rgb),
                    material: mat,
                })
            }
        }
    }
    let cam = game_render.build_camera(m.orbit, m.zoom, m.vp_w, m.vp_h, m.shadows)
    game_render.Scene3D.set(cam, m.insts.view_of())
}

pub fn draw(m: Model, mut v: ui.View<Msg>) {
    let st = game_hud.styles(mut v)
    let paused = m.is_paused()
    let fps_i = m.clock.fps_smooth.round().to_u32()
    let status = if paused { "Paused" } else { "\${fps_i} fps" }
    let subtitle = "\${m.recs.len()} bodies · \${status}"

    v.stack("hud_stack", ui.Box { w: .Fill, h: .Fill }) { mut v =>
        v.col("root", ui.Box { w: .Fill, h: .Fill, gap: 10.0f32, pad: m.safe_area.to_insets() }) { mut v =>
            game_hud.top_bar(
                mut v, st, "${label}", subtitle, paused, m.menu_open,
                .TogglePause, .Reset, .ToggleMenu,
            )
            if m.menu_open {
                v.col("menu_panel", ui.Box { w: .Fill, gap: 10.0f32, style: st.panel }) { mut v =>
                    game_hud.toggle_row(mut v, st, "shadows", "Shadows", m.shadows, .ToggleShadows)
                    game_hud.toggle_row(mut v, st, "sound", "Sound", !m.mixer.muted, .ToggleSound)
                }
            }
            v.spacer("viewport", .Fill, .Fill)
            v.on_input { move ev =>
                let sx = ev.rect.x + ev.x
                let sy = ev.rect.y + ev.y
                match ev.kind {
                    .Down { .. } => ui.Reply.Send(Msg.PtrDown { x: sx, y: sy })
                    .Move => ui.Reply.Send(Msg.PtrMove { x: sx, y: sy })
                    .Up { .. } => ui.Reply.Send(Msg.PtrUp)
                    .Cancel => ui.Reply.Send(Msg.PtrUp)
                    .Wheel { dy, .. } => {
                        let raw = 1.0f32 - dy * 0.0025f32
                        let f = if raw < 0.85f32 { 0.85f32 } else if raw > 1.15f32 { 1.15f32 } else { raw }
                        ui.Reply.Send(Msg.ZoomDelta(f))
                    }
                    _ => ui.Reply.Pass
                }
            }
            v.row("bottom", ui.Box { w: .Fill, style: st.panel }) { mut v =>
                v.spacer("b_gap", .Fill, .Fixed { pt: 1.0f32 })
                ui.kit.button(mut v, "drop", "+6 Bodies", ui.kit.ButtonStyle { kind: .Primary, size: .Md }, .Dark, .DropMore)
            }
        }
        match m.flow.current {
            .Paused => game_hud.pause_overlay(mut v, st, "${label}", .Resume, .Reset, .GoTitle)
            .Title => game_hud.title_overlay(mut v, st, "${label}", "Drag to orbit · Pinch to zoom", m.flow.best_score, .Resume, .Reset)
            _ => {}
        }
    }
}

pub fn on(mut m: Model, move msg: Msg, move cmds: ui.Cmds<Msg>) -> ui.Cmds<Msg> needs { game_platform.PlatformHost } {
    match move msg {
        .TogglePause => {
            m.flow.toggle_pause()
            game_platform.haptic(.Tap, 0.5f32)
        }
        .Resume => {
            m.flow.start_play(0u32)
            game_platform.haptic(.Tap, 0.5f32)
        }
        .Reset => {
            m.flow.start_play(0u32)
            m.menu_open = false
            rebuild(mut m)
            m.mixer.trigger_pop(0.9f32)
            game_platform.haptic(.Medium, 0.8f32)
        }
        .GoTitle => {
            m.menu_open = false
            m.flow.go_title()
            game_platform.haptic(.Tap, 0.5f32)
        }
        .ToggleMenu => { m.menu_open = !m.menu_open }
        .ToggleShadows => {
            m.shadows = !m.shadows
            m.prefs_dirty = true
        }
        .ToggleSound => {
            m.mixer.muted = !m.mixer.muted
            m.prefs_dirty = true
        }
        .DropMore => {
            m.world.wake_all()
            for _ in 0u32..6u32 {
                spawn_body(mut m, math.Vec3.new(m.dice.spread(2.2f32), 6.0f32 + m.dice.unit() * 2.5f32, m.dice.spread(2.2f32)))
            }
            m.mixer.trigger_pop(1.1f32)
            game_platform.haptic(.Light, 0.7f32)
        }
        .TriggerBack => { handle_back(mut m) }
        .PtrDown { x, y } => {
            m.dragging = true
            m.drag_x = x
            m.drag_y = y
        }
        .PtrMove { x, y } => {
            if m.dragging {
                m.orbit.turn(x - m.drag_x, y - m.drag_y)
                m.drag_x = x
                m.drag_y = y
            }
        }
        .PtrUp => { m.dragging = false }
        .ZoomDelta(factor) => {
            m.zoom = game_core.clamp_zoom(m.zoom * factor)
        }
    }
    move cmds
}
EOF

cat > "examples/${name}_android/package.blood" <<EOF
Package {
    name: "${name}_android"
    version: "0.1.0"
    entry: "${name}_android.main"
    deps: [
        Dep { name: "${name}" },
        Dep { name: "game_android", allow_ffi: true },
        Dep { name: "game_render", allow_ffi: true },
        Dep { name: "game_audio", allow_ffi: true },
        Dep { name: "game_hud" },
        Dep { name: "game_platform", allow_ffi: true },
        Dep {
            name: "ui"
            source: .Blood
            allow_ffi: true
            allow_callbacks: ["blood_ui_live_relayout_cb"]
        },
        Dep { name: "ui.android", source: .Blood, allow_ffi: true },
        Dep { name: "ui.tokens", source: .Blood },
    ]
    ffi: Ffi {
        symbols: [
            "blood_android_open",
            "blood_android_close",
            "blood_android_event",
            "blood_android_snapshot",
        ]
    }
}
EOF

cat > "examples/${name}_android/android.env" <<EOF
APP_ENTRY="${name}_android.main"
APP_LIB="${name}"
APP_PACKAGE="${pkg_id}"
APP_LABEL="${label}"
APP_VERSION="0.1.0"
APP_VERSION_CODE="1"
APP_OUT_NAME="${out_name}"
APP_THEME="@style/GameKit"
APP_HAPTICS="true"
# Per-app resource & asset overlays:
# Files under examples/${name}_android/res/ and examples/${name}_android/assets/
# automatically overlay on top of android/res/ and android/assets/ at build time,
# inheriting @style/GameKit, mipmap-anydpi-v26/ic_launcher.xml, and kit fonts.
# Edit examples/${name}_android/res/drawable/ic_launcher_*.xml to customize the icon.
EOF

cat > "examples/${name}_android/res/drawable/ic_launcher_background.xml" <<'EOF'
<?xml version="1.0" encoding="utf-8"?>
<!-- Per-app launcher background (automatically overlaid onto kit android/res/). -->
<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="108dp"
    android:height="108dp"
    android:viewportWidth="108"
    android:viewportHeight="108">

    <path
        android:fillColor="#0F172A"
        android:pathData="M0,0 L108,0 L108,108 L0,108 Z" />

    <path
        android:strokeColor="#1E293B"
        android:strokeWidth="0.75"
        android:strokeAlpha="0.7"
        android:pathData="M18,0 L18,108 M36,0 L36,108 M54,0 L54,108 M72,0 L72,108 M90,0 L90,108 M0,18 L108,18 M0,36 L108,36 M0,54 L108,54 M0,72 L108,72 M0,90 L108,90" />
</vector>
EOF

cat > "examples/${name}_android/res/drawable/ic_launcher_foreground.xml" <<'EOF'
<?xml version="1.0" encoding="utf-8"?>
<!-- Per-app launcher foreground (keep artwork inside the 66dp center safe zone). -->
<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="108dp"
    android:height="108dp"
    android:viewportWidth="108"
    android:viewportHeight="108">

    <path
        android:fillColor="#F8FAFC"
        android:pathData="M54,29 L75.65,41.5 L54,54 L32.35,41.5 Z" />
    <path
        android:fillColor="#DC2626"
        android:pathData="M32.35,41.5 L54,54 L54,79 L32.35,66.5 Z" />
    <path
        android:fillColor="#5B9DFF"
        android:pathData="M54,54 L75.65,41.5 L75.65,66.5 L54,79 Z" />
</vector>
EOF

cat > "examples/${name}_android/main.blood" <<EOF
namespace ${name}_android

pub struct AppState {
    pub surface: ui.android.Surface<${name}.Msg>
    pub model: ${name}.Model
    pub fonts_loaded: bool = false
}

@export("blood_android_open")
pub fn blood_android_open(_snapshot: [u8]) -> u64 {
    let surface = ui.android.Surface.new<${name}.Msg>(512u64, .Dark)
    let model = ${name}.Model.new(game_hud.SafeArea {})
    let state = AppState { surface: move surface, model: move model }
    match std.hot.try_box_new(move state) {
        .Ok(h) => h
        .Err(_) => 0u64
    }
}

@export("blood_android_close")
pub fn blood_android_close(handle: u64) -> bool needs { game_render.Scene3D, game_audio.AudioOut } {
    game_audio.AudioOut.stop()
    game_render.Scene3D.clear()
    std.hot.try_box_drop<AppState>(handle)
}

@export("blood_android_event")
pub fn blood_android_event(
    handle: u64,
    kind: u32,
    mods: u32,
    a: i32,
    b: i32,
    now_ns: u64,
    reduce_motion: bool,
    _text: [u8],
) -> u32 needs { ui.WindowHost, game_render.Scene3D, game_audio.AudioOut, game_platform.PlatformHost } {
    let _ = reduce_motion
    let req: u32 = 0u32
    let claimed = std.hot.try_box_take<AppState>(handle)
    match move claimed {
        .Some(state) => {
            if !state.fonts_loaded {
                game_android.register_fonts(handle)
                state.fonts_loaded = true
            }
            if kind == ui.engine.EV_RESIZE && a > 0 && b > 0 {
                state.model.vp_w = a.to_f32() / 16.0f32
                state.model.vp_h = b.to_f32() / 16.0f32
            }
            let ev = ui.engine.HostEvent { kind, mods, a, b, t_ns: now_ns }
            ui.android.route_with(mut state.surface.inner.window, mut state.model, ev, ${name}.draw, ${name}.on)
            if kind == ui.engine.EV_TICK {
                ${name}.sync_platform(mut state.model)
                state.model.safe_area = game_android.safe_area()
                let hin = game_render.HostInput {}
                game_render.Scene3D.poll_input(mut hin)
                ${name}.apply_host_input(mut state.model, hin)
                ${name}.step_physics(mut state.model, now_ns)
                ${name}.pump_audio(mut state.model)
                ${name}.upload_scene(mut state.model)
                state.surface.inner.window.invalidate()
                state.surface.frame_with(state.model, handle, ${name}.draw)
            }
            req = state.surface.requests(0u32, false) | ui.android.REQ_WANTS_FRAME
            let _ = std.hot.try_box_put(handle, move state)
        }
        .None => {}
    }
    req
}

@export("blood_android_snapshot")
pub fn blood_android_snapshot(_handle: u64, mut _out: [u8]) -> u64 {
    0u64
}

pub fn main() -> u8 { 0u8 }
EOF

cat > "examples/${name}_mac/package.blood" <<EOF
Package {
    name: "${name}_mac"
    version: "0.1.0"
    entry: "${name}_mac.main"
    deps: [
        Dep { name: "${name}" },
        Dep { name: "game_mac", allow_ffi: true },
        Dep { name: "game_render", allow_ffi: true },
        Dep { name: "game_audio", allow_ffi: true },
        Dep { name: "game_hud" },
        Dep { name: "game_platform", allow_ffi: true },
        Dep {
            name: "ui"
            source: .Blood
            allow_ffi: true
            allow_callbacks: ["blood_ui_live_relayout_cb"]
        },
        Dep { name: "ui.tokens", source: .Blood },
    ]
}
EOF

cat > "examples/${name}_mac/main.blood" <<EOF
namespace ${name}_mac

pub struct DesktopState {
    pub model: ${name}.Model
    pub bg_image: ui.ImageId = ui.ImageId.none()
}

fn draw_desktop(s: DesktopState, mut v: ui.View<${name}.Msg>) {
    v.stack("desktop_root", ui.Box { w: .Fill, h: .Fill }) { mut v =>
        if !s.bg_image.is_none() {
            v.image("bg3d", v.vp(), s.bg_image)
        }
        ${name}.draw(s.model, mut v)
        v.key(.Space, ui.Mods {}, .TogglePause)
        v.key(.Char { ch: 'r' }, ui.Mods {}, .Reset)
        v.key(.Char { ch: 'm' }, ui.Mods {}, .ToggleMenu)
        v.key(.Escape, ui.Mods {}, .TriggerBack)
    }
}

fn on_desktop(mut s: DesktopState, move msg: ${name}.Msg, move cmds: ui.Cmds<${name}.Msg>) -> ui.Cmds<${name}.Msg> needs { game_platform.PlatformHost } {
    ${name}.on(mut s.model, move msg, move cmds)
}

pub fn main() -> u8 {
    provide { ui.WindowHost, game_render.Scene3D, game_audio.AudioOut, game_mac.MacHost, game_platform.PlatformHost } {
        let init_w = 430.0f32
        let init_h = 860.0f32
        let sh = ui.Window.open(init_w, init_h, "${label}", .Dark, .Standard)
        if !sh.is_open() { return 2u8 }
        game_mac.register_fonts(mut sh)
        defer sh.close()
        defer game_mac.MacHost.shutdown()

        let w = ui.Scene.open<${name}.Msg>(512u64, init_w, init_h)
        let state = DesktopState { model: ${name}.Model.new(game_hud.SafeArea.desktop()) }
        state.model.vp_w = init_w
        state.model.vp_h = init_h

        let evs: [ui.engine.HostEvent; 64] = [ui.engine.HostEvent { kind: 0u32, mods: 0u32, a: 0, b: 0, t_ns: 0u64 }; 64]
        let rgba: Vec<u8> = Vec.with_capacity(430u64 * 860u64 * 4u64)

        while sh.is_open() {
            let _ = sh.poll_inputs_with(16u64, mut evs, mut w, mut state, ui.OutlineText {}, draw_desktop, on_desktop)
            if !sh.is_open() || w.quit { break }

            let vp = w.slab.v.vp()
            if vp.w > 1.0f32 && vp.h > 1.0f32 {
                state.model.vp_w = vp.w
                state.model.vp_h = vp.h
            }
            let ps = sh.pixel_size()
            let rw = if ps.w > 16u32 { ps.w } else { state.model.vp_w.round().to_u32() }
            let rh = if ps.h > 16u32 { ps.h } else { state.model.vp_h.round().to_u32() }

            let now_ns = std.perf.now_ns()
            ${name}.sync_platform(mut state.model)
            ${name}.step_physics(mut state.model, now_ns)
            ${name}.pump_audio(mut state.model)
            ${name}.upload_scene(mut state.model)

            let need = rw.to_u64() * rh.to_u64() * 4u64
            if rgba.len() != need {
                rgba = Vec.filled(need, 0u8)
            }
            if game_mac.MacHost.render_rgba(rw, rh, mut rgba.view_of_mut()) {
                state.bg_image = sh.replace_image(state.bg_image, rgba.view_of(), rw.to_u64(), rh.to_u64())
            }

            w.invalidate()
            let kind = w.step_host_with(state, mut sh, draw_desktop)
            let _ = sh.present(mut w, kind, true)
        }
        0u8
    }
}
EOF

echo "Scaffolded game '${name}' (${label}):"
echo "  examples/${name}/"
echo "  examples/${name}_android/"
echo "  examples/${name}_mac/"
echo ""
echo "Next steps:"
echo "  just check"
echo "  just run ${name}"
echo "  just build ${name}"
echo "  just install ${name}"
