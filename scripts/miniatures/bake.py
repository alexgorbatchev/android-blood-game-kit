# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "pillow>=11", "meshoptimizer>=0.2.20a0"]
# ///
"""Bakes the tabletop models of World 3D into `examples/showcase_android/assets/worlds/`.

    uv run scripts/miniatures/bake.py SOURCES [village|town|book]...

README.md beside this file lists what SOURCES must hold and where it comes from. Each world becomes a few
packed meshes, one per texture, its pictures, and `<name>.world`, a list that `mini_world.blood` reads.
"""
import heapq, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from kit import *
from land import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../examples/showcase_android/assets/worlds")
BASE = -1.05  # height of the table under every model
# How a lit window looks: bare panes behind leads that the model has, panes with leads of their own, the same
# under a round arch, and a forge.
STYLES = ("bare", "leaded", "arched", "forge")


class World:
    """Collects meshes by texture and writes them."""

    def __init__(self, name, src, table=BASE):
        self.name, self.lines, self.meshes, self.pictures, self.tris = name, [], 0, 0, 0
        os.makedirs(OUT, exist_ok=True)
        for f in os.listdir(OUT):
            if f.startswith(name + "_") or f == name + ".world": os.remove(os.path.join(OUT, f))
        # The table that the model stands on. Every world names the same picture.
        ImageEnhance.Color(Image.open(f"{src}/textures/wood_table_001.jpg").convert("RGB")).enhance(0.62).save(f"{OUT}/table.jpg", quality=86, optimize=True)
        self.pictures = 1; self.lines.append("picture table.jpg")
        r, long, deep = 260.0, 44.0, 26.0
        self.part(quad((-r, table, r), (r, table, r), (r, table, -r), (-r, table, -r),
                       ((r / deep, 0.3 - r / long), (r / deep, 0.3 + r / long), (-r / deep, 0.3 + r / long), (-r / deep, 0.3 - r / long))), 0, 0.85, "ground")

    def picture(self, img, quality=86):
        n = self.pictures; self.pictures += 1
        img.convert("RGB").save(f"{OUT}/{self.name}_{n}.jpg", quality=quality, subsampling=0 if img.width < 1024 else 2, optimize=True)
        self.lines.append(f"picture {self.name}_{n}.jpg")
        return n

    def mesh(self, geo):
        n = self.meshes; self.meshes += 1; self.tris += len(geo.f)
        write_mesh(f"{OUT}/{self.name}_{n}.mesh", geo)
        self.lines.append(f"mesh {self.name}_{n}.mesh")
        return n

    def part(self, geo, pic, rough, kind="solid", tint=0xffffff):
        for g in split(geo): self.lines.append(f"{kind} {self.mesh(g)} {pic} {rough} {tint:06x}")

    def light(self, x, y, z, reach):
        """A lamp that burns after dark, high enough to clear the roof of a well."""
        self.lines.append(f"light {x:.3f} {y + 0.9:.3f} {z:.3f} {reach * 1.3:g}")

    def spin(self, geo, pic, rough, pivot, axis, speed):
        """A part that turns about `axis` through `pivot`, `speed` radians a second."""
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        for g in split(geo.at(move(*-np.asarray(pivot, float)))):
            self.lines.append("spin %d %d %g " % (self.mesh(g), pic, rough) + " ".join("%.4f" % v for v in [*pivot, *axis, speed]))

    def window(self, at, normal, wide, high, style):
        """A window with a candle behind it: its middle, the way it looks, its size and one of `STYLES`."""
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        self.lines.append("window " + " ".join("%.3f" % v for v in [*at, *n, wide, high]) + f" {STYLES.index(style)}")

    def afloat(self, geo, pic, rough, places):
        """A boat that rocks on the water, bow to +z. `places` holds x, z, turn and size of each copy."""
        n = self.mesh(geo); half = (geo.hi - geo.lo) / 2
        for x, z, a, k in places:
            self.lines.append("float %d %d %g " % (n, pic, rough) + " ".join("%.3f" % v for v in (x, 0, z, a, k, half[0] * k, half[2] * k)))

    def water(self, land_or_geo, bed, half, level):
        n = self.mesh(land_or_geo)
        bed.save(f"{OUT}/{self.name}_bed.png", optimize=True)
        self.lines.append(f"water {n} {self.name}_bed.png {half:g} {level:g}")

    def path(self, pts, walkers):
        self.lines.append(f"path {walkers} " + " ".join("%.3f" % v for p in pts for v in p))

    def close(self):
        with open(f"{OUT}/{self.name}.world", "w") as f: f.write("\n".join(self.lines) + "\n")
        size = sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT) if f.startswith(self.name))
        print(f"{self.name}: {self.meshes} meshes, {self.tris} triangles, {self.pictures} pictures, {size // 1024} KB")


def detour(line, standing, height, reach=0.21, cell=0.07):
    """The line, led round everything that stands between ankle and hat of a walker of width `reach` * 2."""
    line = np.asarray(line, float); lo = line.min(0) - 1.5; shape = np.ceil((line.max(0) + 1.5 - lo) / cell).astype(int) + 1
    rng = np.random.default_rng(5); taken = np.zeros(shape, bool)
    xs, zs = np.meshgrid(lo[0] + np.arange(shape[0]) * cell, lo[1] + np.arange(shape[1]) * cell, indexing="ij")
    floor = height(xs, zs)
    for g in standing:
        a, b, c = (g.p[g.f[:, i]] for i in range(3))
        n = np.ceil(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 / 0.002).astype(int).clip(1, 4000)
        k = np.repeat(np.arange(len(n)), n); u, v = rng.random((2, len(k))); over = u + v > 1; u[over], v[over] = 1 - u[over], 1 - v[over]
        q = a[k] + (b[k] - a[k]) * u[:, None] + (c[k] - a[k]) * v[:, None]
        at = np.round((q[:, [0, 2]] - lo) / cell).astype(int)
        near = ((at >= 0) & (at < shape)).all(1); q, at = q[near], at[near]
        if not len(q): continue
        up = q[:, 1] - floor[at[:, 0], at[:, 1]]
        at = at[(up > 0.07) & (up < 0.4)]; taken[at[:, 0], at[:, 1]] = True
    r = int(np.ceil(reach / cell)); wide = taken.copy()
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if i * i + j * j <= (reach / cell) ** 2: wide |= np.roll(taken, (i, j), (0, 1))
    # Only what the open can reach: not the inside of a well.
    reached = np.zeros(shape, bool); reached[0], reached[-1], reached[:, 0], reached[:, -1] = True, True, True, True; reached &= ~wide
    while True:
        more = reached.copy()
        more[1:] |= reached[:-1]; more[:-1] |= reached[1:]; more[:, 1:] |= reached[:, :-1]; more[:, :-1] |= reached[:, 1:]; more &= ~wide
        if (more == reached).all(): break
        reached = more
    wide = ~reached
    cost = 1 + 12 * to_line(xs, zs, line) ** 2
    def free(p):
        d = np.hypot(xs - p[0], zs - p[1]) + 1e6 * wide
        return np.unravel_index(d.argmin(), shape)
    start, end = free(line[0]), free(line[-1])
    best, back, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        d, p = heapq.heappop(queue)
        if p == end: break
        if d > best[p]: continue
        for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = (p[0] + i, p[1] + j)
            if not (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]) or wide[q]: continue
            e = d + np.hypot(i, j) * cost[q]
            if e < best.get(q, 1e9): best[q] = e; back[q] = p; heapq.heappush(queue, (e, q))
    assert end in back, "nothing leads round the things on this road"
    way = [end]
    while way[-1] != start: way.append(back[way[-1]])
    way = np.array(way[::-1], float) * cell + lo
    for _ in range(3): way[1:-1] = (way[:-2] + way[1:-1] * 2 + way[2:]) / 4
    return way[np.unique(np.r_[0:len(way):3, len(way) - 1])]


def scatter(rng, land, count, gap, allowed):
    """Random places on the land, no two closer than `gap`, where `allowed(x, z)` is likely."""
    out = []
    for _ in range(count * 60):
        if len(out) >= count: break
        x, z = rng.uniform(-land.hx, land.hx), rng.uniform(-land.hz, land.hz)
        if not land.inside(x, z, 0.35) or rng.random() > allowed(x, z): continue
        if any((x - a) ** 2 + (z - b) ** 2 < gap * gap for a, b in out): continue
        out.append((x, z))
    return out


def plant(rng, land, spots, atlas_rects, wild, tall=(0.75, 1.25)):
    """Trees on `spots`. `wild(x, z)` is the share of firs among them."""
    r = atlas_rects
    leafs = [leafy_tree(rng, r[k], r["bark"]) for k in ("leaf_a", "leaf_b", "leaf_a", "leaf_b")]
    firs = [fir_tree(rng, r["fir"], r["bark"]) for _ in range(3)]
    out = []
    for x, z in spots:
        t = firs[rng.integers(3)] if rng.random() < wild(x, z) else leafs[rng.integers(4)]
        s = rng.uniform(*tall) * (1.15 if t in firs else 0.95)
        out.append(t.at(move(x, float(land.height(x, z)) - 0.03, z) @ turn_y(rng.random() * 6.28) @ grow((s, s * rng.uniform(0.9, 1.15), s))))
    return join(out)


def nature(atlas, rng, src):
    atlas.add("leaf_a", leaf_picture(rng, (28, 46, 14), (126, 150, 52), flat=True), 256)
    atlas.add("leaf_b", leaf_picture(rng, (44, 50, 12), (170, 156, 56), flat=True), 256)
    atlas.add("fir", leaf_picture(rng, (14, 32, 20), (66, 100, 52)), 256)
    atlas.add("rock", Image.open(f"{src}/textures/aerial_rocks_02.jpg").point(lambda v: min(255, int(v * 1.1))), 128)
    atlas.add("bark", Image.open(f"{src}/textures/brown_mud_leaves_01.jpg").resize((128, 128)).point(lambda v: int(v * 0.6)), 64)


def model(path, atlas, name, size, share, drop=(), sizes={}, light=1.0, flat=None):
    """A model with its feet on the ground, half a unit wide on its longer side, in the atlas `name`."""
    parts = [p for p in read_gltf(path) if p.material not in drop]
    for p in parts:
        if flat and p.material in flat:
            # Painted ground round the house: gone, the land has its own.
            tri = p.geo.p[p.geo.f]; low, high = p.geo.lo[1], p.geo.hi[1]
            up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); up = up[:, 1] / np.maximum(np.linalg.norm(up, axis=1), 1e-12)
            p.geo = p.geo.keep(~((up > 0.8) & (tri[..., 1].max(1) < low + flat[p.material] * (high - low))))
    lo = np.min([p.geo.lo for p in parts], 0); hi = np.max([p.geo.hi for p in parts], 0)
    k = 1 / max(hi[0] - lo[0], hi[2] - lo[2])
    fit = grow(k) @ move(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2)
    for p in parts:
        key = f"{name}:{p.material}"
        if key not in atlas.items: atlas.add(key, dress(p.image, light), sizes.get(p.material, size))
        p.key, p.geo, p.matrix = key, p.geo.at(fit).simpler(share), fit @ p.matrix
    return parts


def wear(parts, rects, pages, at, only=None):
    """Adds the parts of a model, placed by `at`, to the meshes of their atlas pages."""
    for p in parts:
        if only and not only(p): continue
        page, rect = rects[p.key]
        pages.setdefault(page, []).append(p.geo.at(at).in_rect(rect))


def row(xs, y, wide, high, style="leaded"): return [(x, y, wide, high, style) for x in xs]


# The windows of the village's houses, in the units of `model`: for each side, seen from +z, +x, -z and -x, the
# middle, the size and the style. A `~` before the style marks a hole in the wall.
WINDOWS = {
    "tavern": ([(-0.045, 0.495, 0.17, 0.10, "leaded")],
               [(0.093, 0.155, 0.125, 0.12, "leaded"), *row((-0.17, 0.178), 0.495, 0.085, 0.085)],
               [(0.057, 0.495, 0.185, 0.105, "leaded")],
               [(0.112, 0.150, 0.15, 0.105, "leaded"), *row((-0.175, 0.172), 0.495, 0.085, 0.085)]),
    "romano": ([(-0.19, 0.56, 0.14, 0.075, "leaded"), (0.227, 0.215, 0.055, 0.085, "leaded")],
               [(0.175, 0.475, 0.062, 0.08, "arched"), (0.205, 0.255, 0.06, 0.09, "leaded")],
               [(0.155, 0.222, 0.12, 0.075, "leaded")], [(0.13, 0.247, 0.078, 0.10, "leaded")]),
    "manor": ([(0.172, 0.672, 0.045, 0.072, "arched"), (0.185, 0.477, 0.08, 0.075, "leaded"), *row((-0.03, 0.165, 0.34), 0.287, 0.05, 0.072),
               *row((-0.027, 0.165, 0.337), 0.112, 0.042, 0.072, "arched"), (-0.365, 0.287, 0.042, 0.078, "arched")],
              [*row((-0.335, -0.14, 0.093, 0.297), 0.287, 0.05, 0.072), *row((-0.33, -0.14, 0.097, 0.297), 0.112, 0.042, 0.072, "arched")],
              [(-0.22, 0.482, 0.042, 0.08, "arched"), *row((-0.31, -0.133), 0.287, 0.05, 0.072), (0.365, 0.287, 0.042, 0.078, "arched"),
               *row((-0.302, -0.135), 0.112, 0.042, 0.072, "arched")],
              [*row((-0.29, -0.09, 0.337), 0.287, 0.05, 0.072), (0.16, 0.287, 0.042, 0.078, "arched"), *row((-0.297, 0.333), 0.112, 0.042, 0.072, "arched"),
               (-0.213, 0.527, 0.032, 0.05, "arched"), (0.243, 0.625, 0.042, 0.068, "arched")]),
    "doni": ([(-0.007, 0.212, 0.085, 0.085, "leaded")], row((-0.03, 0.04), 0.62, 0.046, 0.088, "bare"),
             [(0.007, 0.212, 0.085, 0.085, "leaded")], row((-0.033, 0.037), 0.62, 0.046, 0.088, "bare")),
    "smith": ([(-0.138, 0.283, 0.10, 0.04, "~leaded")], [(-0.173, 0.09, 0.06, 0.036, "forge")], [],
              [(-0.185, 0.242, 0.095, 0.085, "~leaded"), (0.107, 0.245, 0.10, 0.085, "~leaded")]),
    "mill": ([(0.087, 0.435, 0.045, 0.055, "leaded")], [], [], []),
    "old_mill": ([(0.217, 0.355, 0.08, 0.062, "leaded")], [], [], []),
}


def light_windows(w, name, parts, at, size):
    """Finds each of the model's windows on its walls and puts a light there."""
    geo = join([p.geo for p in parts])
    for side, windows in enumerate(WINDOWS[name]):
        turned = geo.at(turn_y(-side * np.pi / 2))
        a, b, c = (turned.p[turned.f[:, i]] for i in range(3))
        e, f = (b - a)[:, :2], (c - a)[:, :2]; area = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]; flat = np.abs(area) > 1e-12

        def wall(x, y):
            """How far out the model reaches at (x, y), seen from this side."""
            q = np.array([x, y]) - a[:, :2]; safe = np.where(flat, area, 1)
            u, v = (q[:, 0] * f[:, 1] - q[:, 1] * f[:, 0]) / safe, (e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0]) / safe
            on = flat & (u >= 0) & (v >= 0) & (u + v <= 1)
            return (a[:, 2] + u * (b - a)[:, 2] + v * (c - a)[:, 2])[on].max(initial=-9)

        for x, y, wide, high, style in windows:
            hole = style.startswith("~"); r = 0.62 if hole else 0.3
            z = np.median([wall(x + i * wide * r, y + j * high * r) for i in (-1, 0, 1) for j in (-1, 0, 1) if not hole or i or j])
            assert z > -1, f"no wall behind a window of {name}"
            m = at @ turn_y(side * np.pi / 2)
            w.window((m @ (x, y, z + (0.0 if hole else 0.006), 1))[:3], m[:3, 2], wide * size, high * size, style.lstrip("~"))


# --- Village ---

def village(src):
    rng = np.random.default_rng(11)
    w = World("village", src); m = f"{src}/models"; atlas = Atlas()
    tavern = model(f"{m}/tavern.glb", atlas, "tavern", 1024, 1, flat={"Tavern_28": 0.13}, light=1.12)
    romano = model(f"{m}/romano.glb", atlas, "romano", 512, 0.6, drop=("Ground", "Chairs"), light=1.12,
                   sizes={"Balcony": 256, "House_04": 256})
    manor = model(f"{m}/manor.glb", atlas, "manor", 1024, 0.5, light=1.05)
    doni = model(f"{m}/doni.glb", atlas, "doni", 512, 0.2, light=1.2, sizes={"LowerWoodWind": 256, "TopWood": 256})
    smith = model(f"{m}/blacksmith.glb", atlas, "smith", 256, 0.45, drop=("GroundMat", "InteriorItemsMat"), light=1.1,
                  sizes={"WoodExteriorMat": 512, "blacksmithsMat": 512})
    mill = model(f"{m}/windmill.glb", atlas, "mill", 128, 0.4, drop=("Plane",), light=1.15,
                 sizes={k: 256 for k in ("Dach_1", "Body1_2", "Body1_5", "Kamni", "01_-_Default", "Opora")})
    old_mill = model(f"{m}/old_mill.glb", atlas, "old_mill", 256, 0.7, light=1.9)
    fair = model(f"{m}/fair.glb", atlas, "fair", 256, 0.16, drop=("Ground", "Figure", "Barbeque", "Log_fight", "Quintain", "stocks"))
    ruins = model(f"{m}/ruins.glb", atlas, "ruins", 128, 0.16, drop=("Ground", "Wall", "Balustrade", "Bridge_pillar", "Debris", "arch", "Potatoes", "Carrot_pile", "Statue"),
                  sizes={"Market_stall": 256, "Hand_cart": 256}, light=1.1)
    nature(atlas, rng, src)
    atlas.add("soil", soil_picture(rng, f"{src}/textures"), 512)
    atlas.add("resin", resin_picture(), 64)
    planks = Image.open(f"{src}/textures/dark_wooden_planks.jpg")
    atlas.add("frame", planks.point(lambda v: min(255, int(v * 1.25))), 256)
    atlas.add("stone", Image.open(f"{src}/textures/cobblestone_floor_08.jpg"), 256)
    atlas.add("wood", planks.point(lambda v: min(255, int(v * 2.0))), 128)
    atlas.add("wheat", leaf_picture(rng, (120, 88, 30), (226, 184, 86)), 128)
    pictures, rects = atlas.pack()

    level = 0.0
    river_line = curve([(2.4, -9.5), (3.4, -6.2), (2.6, -3.0), (3.7, 0.4), (3.2, 3.6), (4.8, 6.6), (4.6, 9.4)])
    high = curve([(-3.6, 9.4), (-3.1, 5.6), (-1.6, 1.6), (0.6, 0.75), (3.6, 0.55), (6.0, 0.9), (8.0, 0.2), (10.4, -0.4)])
    lane = curve([(-1.6, 1.4), (-1.9, -1.4), (-3.4, -2.9), (-5.6, -3.5), (-7.3, -4.9)])
    east = curve([(6.2, 0.8), (6.3, -2.0), (7.0, -4.2)])
    farm = curve([(-2.6, 3.9), (-5.0, 3.3), (-7.6, 3.5)])
    roads = [(high, 0.42), (lane, 0.30), (east, 0.27), (farm, 0.26)]
    # x, z, turn, width, parts
    houses = [(-3.4, -5.3, 0.25, 3.5, manor), (-4.6, 0.9, 2.05, 2.5, tavern), (0.6, -1.75, 0.0, 2.5, romano),
              (-5.0, 5.6, 0.2, 2.5, doni), (0.6, 3.5, 2.7, 2.3, smith), (-7.5, -6.0, 0.7, 2.5, mill),
              (7.7, 2.8, 3.35, 2.3, romano), (7.3, -5.7, -0.4, 2.7, old_mill), (5.6, 4.4, 1.2, 2.2, doni), (-7.4, -0.6, 1.9, 2.2, doni)]
    hills = [(-7.7, -6.2, 0.95, 2.3), (-3.4, -6.2, 0.5, 2.6), (7.6, -6.1, 0.8, 2.4), (8.4, 6.6, 0.35, 2.0)]
    fields = [(-7.3, 5.9, 1.5, 1.15, 0.15), (8.1, 6.1, 1.0, 1.3, -0.2), (0.2, 6.6, 1.35, 0.95, 0.08)]
    bumps = [(rng.uniform(-9, 9), rng.uniform(-8, 8), rng.uniform(-0.07, 0.09), rng.uniform(0.8, 1.8)) for _ in range(46)]

    def raw(x, z):
        y = np.full(np.shape(x), 0.36)
        for a, b, h, r in hills: y = y + h * np.exp(-((x - a) ** 2 + (z - b) ** 2) / (r * r))
        for a, b, h, r in bumps: y = y + h * np.exp(-((x - a) ** 2 + (z - b) ** 2) / (r * r))
        return y

    feet = [(x, z, s * 0.52, float(raw(np.float64(x), np.float64(z)))) for x, z, _, s, _ in houses]

    def height(x, z):
        y = raw(x, z)
        for a, b, r, h in feet:
            y = y + (h - y) * smooth(r + 0.75, r, np.hypot(x - a, z - b))
        d = to_line(x, z, river_line)
        wide = 0.80 + 0.12 * np.sin(z * 1.7) + 0.08 * np.sin(z * 3.9 + 1)
        return y + (-0.62 - y) * smooth(wide + 0.62, wide - 0.45, d)

    land = Land(9.3, 8.2, 1.7, height, level)

    paint = Paint(land, f"{src}/textures"); paint.grass()
    gx, gz = np.gradient(paint.y, axis=1), np.gradient(paint.y, axis=0)
    steep = np.hypot(gx, gz) * paint.w / (2 * land.hx)
    paint.lay(paint.tex("aerial_rocks_02", 2.6) * (1.0, 0.96, 0.85), smooth(0.55, 0.95, steep) * 0.8)
    water_d = to_line(paint.x, paint.z, river_line)
    sand = paint.tex("coast_sand_02", 1.6) * (1.12, 1.06, 0.95)
    paint.lay(sand, smooth(0.20, 0.06, paint.y) * smooth(2.4, 1.2, water_d))
    ragged = 0.22 * (paint.noise(60) - 0.5) + 0.3 * (paint.noise(16) - 0.5)
    dirt = paint.tex("dirt_aerial_03", 1.9) * (1.3, 1.16, 0.98)
    for line, half in roads:
        d = to_line(paint.x, paint.z, line) + ragged
        paint.lay(dirt, smooth(half + 0.14, half - 0.04, d) * 0.95)
        rut = np.abs(np.abs(d) - half * 0.45)
        paint.lay(dirt * 0.72, smooth(0.07, 0.0, rut) * 0.5)
    square = np.hypot((paint.x + 1.5) / 1.25, (paint.z - 1.35) / 1.0) + ragged * 1.2
    paint.lay(paint.tex("cobblestone_floor_08", 0.95) * (1.12, 1.05, 0.95), smooth(1.5, 1.32, square))
    crops = []
    for a, b, hw, hd, turn in fields:
        c, s = np.cos(turn), np.sin(turn)
        fx, fz = (paint.x - a) * c - (paint.z - b) * s, (paint.x - a) * s + (paint.z - b) * c
        inner = np.minimum(hw - np.abs(fx), hd - np.abs(fz)) + ragged * 0.3
        rows = 0.5 + 0.5 * np.sin(fx * 26)
        paint.lay(dirt * (0.62, 0.5, 0.4) * (0.75 + 0.5 * rows)[..., None], smooth(-0.02, 0.08, inner))
        crops.append((a, b, hw, hd, turn))

    pages = {}
    for x, z, a, s, parts in houses:
        at = move(x, float(height(np.float64(x), np.float64(z))) - 0.02, z) @ turn_y(a) @ grow(s)
        sails = parts is mill
        wear(parts, rects, pages, at, (lambda p: not (sails and p.material.startswith("01_-_Default"))))

    def prop(parts, name, x, z, a, s):
        chosen = [p for p in parts if p.material == name]
        lo = np.min([p.geo.lo for p in chosen], 0); hi = np.max([p.geo.hi for p in chosen], 0)
        k = s / max(hi[0] - lo[0], hi[2] - lo[2])
        at = move(x, float(height(np.float64(x), np.float64(z))), z) @ turn_y(a) @ grow(k) @ move(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2)
        wear(chosen, rects, pages, at)

    prop(ruins, "Market_stall", -0.45, 1.75, 2.4, 0.85); prop(ruins, "Market_stall", -2.35, 0.55, 0.5, 0.85)
    prop(ruins, "Hand_cart", -1.35, 2.35, 1.0, 0.62); prop(ruins, "Barrel_on_cart", -3.35, 1.95, 0.4, 0.55)
    prop(ruins, "Vase_01", -2.1, 0.95, 0.0, 0.13); prop(ruins, "Vase_02", -0.75, 1.35, 0.0, 0.14)
    prop(ruins, "Hand_cart", 5.4, 1.75, -0.6, 0.62); prop(ruins, "Table", -0.15, 1.25, 0.6, 0.36)
    prop(fair, "Tent", 7.55, -1.5, -0.9, 1.35); prop(fair, "Tent", 8.35, -2.95, -0.4, 1.15); prop(fair, "Cart", 6.95, -0.35, 0.8, 0.75)
    prop(fair, "Cart", -5.9, 4.0, 0.2, 0.75); prop(fair, "Barrel", -3.5, 0.35, 0, 0.2); prop(fair, "Barrel", -3.3, 0.55, 0, 0.18)
    prop(fair, "Barrel", 1.75, 2.75, 0, 0.2); prop(fair, "Bench", -1.95, 1.75, 1.2, 0.5); prop(fair, "Barrel", 6.55, 3.9, 0, 0.2)

    page0 = lambda name: pages.setdefault(rects[name][0], [])
    # Wheat stands in rows on two of the fields; the third is ploughed.
    for a, b, hw, hd, turn in crops[:2]:
        for i in range(int(hw * 2 / 0.2)):
            fx = -hw + 0.14 + i * 0.2
            for j in range(int(hd * 2 / 0.42)):
                fz = -hd + 0.2 + j * 0.42
                if rng.random() < 0.06: continue
                px, pz = a + fx * np.cos(turn) + fz * np.sin(turn), b - fx * np.sin(turn) + fz * np.cos(turn)
                if not land.inside(px, pz, 0.15): continue
                y = float(height(np.float64(px), np.float64(pz)))
                page0("wheat").append(box((-0.065, -0.02, -0.19), (0.065, 0.17 + 0.05 * rng.random(), 0.19))
                                      .at(move(px, y, pz) @ turn_y(turn + rng.uniform(-0.08, 0.08))).in_rect(rects["wheat"][1]))
    page0("stone").append(bridge((2.45, 0.62), (4.75, 0.66), 0.92, 0.40, rects["stone"][1]))
    page0("stone").append(well(rects["stone"][1]).at(move(-1.5, float(height(np.float64(-1.5), np.float64(1.3))), 1.3)))
    page0("wood").append(well_roof(rects["wood"][1]).at(move(-1.5, float(height(np.float64(-1.5), np.float64(1.3))), 1.3)))
    for pts in ([(-9.0, 4.35), (-5.9, 4.6)], [(-5.75, 4.75), (-5.75, 7.2)], [(6.9, 4.6), (9.1, 4.75)], [(-8.9, -3.4), (-6.7, -2.4)], [(4.9, -3.6), (5.3, -6.4)]):
        page0("wood").append(fence(land, pts, rects["wood"][1]))

    standing = [g for v in pages.values() for g in v]
    paint.shade_under(standing)
    free = blur(paint.feet, 13) < 0.02

    def texel(x, z): return (min(paint.h - 1, int((z / land.hz * 0.5 + 0.5) * paint.h)), min(paint.w - 1, int((x / land.hx * 0.5 + 0.5) * paint.w)))
    woods = paint.noise(4, 2)

    def allowed(x, z):
        if not free[texel(x, z)] or height(np.float64(x), np.float64(z)) < 0.2: return 0
        if min(float(to_line(x, z, l)) - r for l, r in roads) < 0.34 or np.hypot((x + 1.5) / 1.25, (z - 1.35)) < 1.8: return 0
        for a, b, hw, hd, _ in fields:
            if abs(x - a) < hw + 0.3 and abs(z - b) < hd + 0.3: return 0
        edge = max(abs(x) / land.hx, abs(z) / land.hz)
        return float(np.clip(smooth(0.46, 0.6, woods[texel(x, z)]) * 0.8 + smooth(0.6, 0.95, edge) * 0.55 + 0.05, 0, 1))
    spots = scatter(rng, land, 170, 0.52, allowed)
    trees = plant(rng, land, spots, {k: v[1] for k, v in rects.items()}, lambda x, z: float(np.clip(0.55 - z * 0.09, 0.05, 0.95)))
    rocks = []
    for x, z in scatter(rng, land, 46, 0.5, lambda x, z: 1.0 if -0.35 < height(np.float64(x), np.float64(z)) < 0.24 else 0.03 * bool(free[texel(x, z)])):
        r = rng.uniform(0.07, 0.2)
        rocks.append(boulder(rng, rects["rock"][1]).at(move(x, float(height(np.float64(x), np.float64(z))), z) @ turn_y(rng.random() * 6.28) @ grow(r)))
    page0("rock").append(join(rocks))
    page0("leaf_a").append(trees); paint.shade_under([trees])
    page0("soil").append(sides(land, BASE, rects["soil"][1], rects["resin"][1], rects["frame"][1]))

    ground = w.picture(paint.picture(), 84)
    pics = [w.picture(p, 84) for p in pictures]
    w.part(land.ground(), ground, 0.93, "ground")
    for page, geos in sorted(pages.items()): w.part(join(geos), pics[page], 0.82)
    x, z, a, s, _ = houses[5]
    at = move(x, float(height(np.float64(x), np.float64(z))) - 0.02, z) @ turn_y(a) @ grow(s)
    turning(w, [p for p in mill if p.material == "01_-_Default"], rects, pics, at, (1, 0, 0), 0.55)
    still = [p for p in mill if p.material == "01_-_Default_0"]
    if still: w.part(join([p.geo.at(at).in_rect(rects[p.key][1]) for p in still]), pics[rects[still[0].key][0]], 0.82)
    bed, half = land.bed_picture(); w.water(land.water(), bed, half, level)
    names = {id(tavern): "tavern", id(romano): "romano", id(manor): "manor", id(doni): "doni", id(smith): "smith", id(mill): "mill", id(old_mill): "old_mill"}
    for x, z, a, s, parts in houses:
        light_windows(w, names[id(parts)], parts, move(x, float(height(np.float64(x), np.float64(z))) - 0.02, z) @ turn_y(a) @ grow(s), s)

    def step(x, z):
        over = (2.3 < x) & (x < 4.9) & (abs(z - 0.64) < 0.5)
        return np.where(over, bridge_height(np.clip(x, 2.45, 4.75), 2.45, 4.75, 0.40), height(x, z))
    solid = [g for v in pages.values() for g in v]
    walk = lambda line: [(x, step(x, z), z) for x, z in detour([p for p in line if land.inside(*p, 0.5)], solid, step)]
    for x, z, r in ((-1.5, 1.9, 3.4), (-4.0, -3.6, 3.2), (6.0, 1.7, 3.0), (-3.2, 4.4, 3.0)):
        w.light(x, float(height(np.float64(x), np.float64(z))) + 0.9, z, r)
    w.path(walk(high), 4); w.path(walk(lane), 2); w.path(walk(east), 1); w.path(walk(farm), 1)
    w.close()


# --- Town ---

class Kit:
    """Builds houses from the pieces of the MegaKit, in its own metres, and sorts them by material and tint."""

    def __init__(self, folder):
        self.folder, self.cache, self.parts, self.windows = folder, {}, {}, []

    def piece(self, name, share=1.0):
        if name not in self.cache:
            self.cache[name] = [(p.material.removeprefix("MI_"), p.geo.simpler(share, 0.03))
                                for p in read_gltf(f"{self.folder}/{name}.gltf") if "Vine" not in p.material]
        return self.cache[name]

    def put(self, name, at, tints={}, share=1.0):
        for material, geo in self.piece(name, share):
            if material == "WoodTrim_Wear": material = "WoodTrim"
            tint = tints.get(material, 0xffffff)
            if tint == "slate": material, tint = "Slate", 0xffffff
            self.parts.setdefault((material, tint), []).append(geo.at(at))
            if material == "WindowGlass":
                # The light goes a hair before the glass, behind the leads.
                n = geo.n.mean(0); size = geo.hi - geo.lo; across = size[0] if abs(n[2]) > 0.5 else size[2]
                scale = np.linalg.norm(at[:3, :3], axis=0)
                self.windows.append(((at @ [*((geo.lo + geo.hi) / 2 + n * 0.012), 1])[:3], at[:3, :3] @ n, across * scale[0], size[1] * scale[1]))

    def house(self, at, wide, deep, floors, tints, rng, tower=False, door="front", chimney=True, jetty=1.05, dormers=0):
        """`wide` runs along x and carries the gable, `deep` along z, both in metres. The door looks to +z."""
        y = 0.0
        for level, wall in enumerate(floors):
            out = at if level == 0 or tower else at @ grow((jetty, 1, jetty))
            for side in range(4):
                length, away = (wide, deep) if side % 2 == 0 else (deep, wide)
                n = length // 2; turned = out @ turn_y(side * np.pi / 2)
                for i in range(n):
                    here = turned @ move(-length / 2 + 1 + 2 * i, y, away / 2)
                    front = side == (0 if door == "front" else 1)
                    if level == 0 and front and i == n // 2:
                        self.put(f"Wall_{wall}_Door_Round", here, tints)
                        self.put("Door_1_Round", here @ move(-0.51, 0, -0.06), tints, 0.5)
                        continue
                    r = rng.random()
                    if tower and i != n // 2: r = 1
                    if r < 0.62:
                        self.put(f"Wall_{wall}_Window_Wide_Flat", here, tints); self.put("Window_Wide_Flat1", here, tints)
                        if rng.random() < 0.6 and n > 1: self.put("WindowShutters_Wide_Flat_Open", here, tints)
                    else: self.put(f"Wall_{wall}_Straight", here, tints)
                self.put("Corner_Exterior_Wood", turned @ move(-length / 2, y, away / 2), tints)
            y += 3.0
        up = at @ move(0, y, 0) @ (np.eye(4) if tower else grow((jetty, 1, jetty)) if len(floors) > 1 else np.eye(4))
        if tower:
            self.put("Roof_Tower_RoundTiles", up, tints, 0.5)
            return
        roof = f"Roof_RoundTiles_{wide}x{deep}"
        lo = min(g.lo[2] for _, g in self.piece(roof, 0.5)); hi = max(g.hi[2] for _, g in self.piece(roof, 0.5))
        self.put(roof, up @ move(0, 0, -(lo + hi) / 2), tints, 0.5)
        for turn in (0, np.pi): self.put(f"Roof_Front_Brick{wide}", up @ turn_y(turn) @ move(0, 0, deep / 2), tints)
        if chimney: self.put("Prop_Chimney", up @ move(-wide * 0.24, wide * 0.18, -deep * 0.2) @ grow((0.9, 1.0, 0.9)), tints, 0.5)
        for i in range(dormers):
            self.put("Roof_Dormer_RoundTile", up @ move(wide * 0.2, wide * 0.24, (i - (dormers - 1) / 2) * 3.4) @ grow(0.85), tints, 0.6)


def town(src):
    rng = np.random.default_rng(4)
    w = World("town", src); m = f"{src}/models"; atlas = Atlas()
    ruins = model(f"{m}/ruins.glb", atlas, "ruins", 128, 0.16, sizes={"Market_stall": 256}, light=1.1,
                  drop=("Ground", "Wall", "Balustrade", "Bridge_pillar", "Debris", "arch", "Potatoes", "Carrot_pile", "Statue", "Hand_cart", "Vase_01", "Vase_02", "Table"))
    fair = model(f"{m}/fair.glb", atlas, "fair", 128, 0.16, drop=("Ground", "Figure", "Barbeque", "Log_fight", "Quintain", "stocks", "Tent", "Cart"))
    nature(atlas, rng, src)
    atlas.add("soil", soil_picture(rng, f"{src}/textures"), 512)
    atlas.add("resin", resin_picture(), 64)
    planks = Image.open(f"{src}/textures/dark_wooden_planks.jpg")
    atlas.add("frame", planks.point(lambda v: min(255, int(v * 1.25))), 256)
    atlas.add("deck", planks.point(lambda v: min(255, int(v * 1.7))), 256)
    atlas.add("stone", Image.open(f"{src}/textures/cobblestone_floor_08.jpg"), 256)
    atlas.add("sail", sail_picture(), 128)
    atlas.add("MetalOrnaments", Image.open(f"{src}/kit/T_MetalOrnaments_BaseColor.png"), 64)
    atlas.add("Brick", Image.open(f"{src}/kit/T_Brick_BaseColor.png"), 256)
    atlas.add("RedBrick", Image.open(f"{src}/kit/T_RedBrick_BaseColor.png"), 128)
    pictures, rects = atlas.pack()

    level, quay_z, x0, x1 = 0.0, 3.55, -6.2, 5.2
    bumps = [(rng.uniform(-9, 9), rng.uniform(-8, 3), rng.uniform(-0.05, 0.08), rng.uniform(0.8, 1.8)) for _ in range(40)]

    def shore(x):
        """Where the land ends: a straight quay between two beaches."""
        return np.where(x < x0, quay_z + 1.7 * smooth(x0, x0 - 2.6, x), np.where(x > x1, quay_z - 2.6 * smooth(x1 + 0.2, x1 + 3.8, x), quay_z))

    def height(x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        y = 0.42 + 1.25 * smooth(-2.6, -7.6, z) + 0.25 * smooth(4.0, 9.0, np.abs(x)) * smooth(3, -4, z)
        for a, b, h, r in bumps: y = y + h * np.exp(-((x - a) ** 2 + (z - b) ** 2) / (r * r)) * smooth(3.4, 5.0, np.hypot(x * 0.8, z - 0.9))
        d = shore(x) - z
        quay = smooth(x0 - 0.5, x0 + 0.05, x) * smooth(x1 + 0.5, x1 - 0.05, x)
        beach = -0.85 + (y + 0.85) * smooth(-1.5, 0.75, d)
        wall = np.where(d > 0, y, -0.8)
        return beach * (1 - quay) + wall * quay

    land = Land(9.3, 8.2, 1.7, height, level)
    paint = Paint(land, f"{src}/textures", seed=8); paint.grass()
    ragged = 0.22 * (paint.noise(60) - 0.5) + 0.3 * (paint.noise(16) - 0.5)
    dirt = paint.tex("dirt_aerial_03", 1.9) * (1.3, 1.16, 0.98)
    sand = paint.tex("coast_sand_02", 1.6) * (1.12, 1.06, 0.95)
    paint.lay(sand, smooth(0.26, 0.08, paint.y))
    cobbles = paint.tex("cobblestone_floor_08", 0.95) * (1.1, 1.05, 0.97)
    west = curve([(-2.0, 0.9), (-4.4, 0.1), (-6.2, -0.7), (-8.0, -0.3), (-10, 0.4)])
    north = curve([(1.9, -0.4), (2.35, -2.6), (2.1, -4.6), (0.3, -5.9), (-2.4, -6.3), (-5.2, -5.5), (-6.6, -3.6), (-6.2, -0.8)])
    east = curve([(2.0, 0.9), (4.6, 0.3), (6.6, -0.8), (8.2, -1.6), (10, -1.8)])
    roads = [(west, 0.42), (north, 0.34), (east, 0.42)]
    for line, half in roads:
        d = to_line(paint.x, paint.z, line) + ragged
        near = smooth(6.8, 5.2, np.hypot(paint.x, paint.z - 0.8))
        paint.lay(dirt, smooth(half + 0.14, half - 0.04, d) * 0.95)
        paint.lay(cobbles * 0.9, smooth(half + 0.04, half - 0.1, d) * near)
    square = np.maximum(np.abs(paint.x) - 2.55, np.maximum(-0.95 - paint.z, paint.z - 3.6)) + ragged * 0.6
    paint.lay(cobbles, smooth(0.1, -0.1, square))
    along = np.maximum(np.maximum(x0 - 0.1 - paint.x, paint.x - x1 - 0.1), np.maximum(2.45 - paint.z, paint.z - 3.7)) + ragged * 0.4
    paint.lay(cobbles * (0.95, 0.95, 0.98), smooth(0.08, -0.08, along))

    # x, z, turn, width, depth, storeys, roof, plaster, more
    s = 0.33; quarter = np.pi / 2
    RED, BLUE, BROWN = 0xffffff, "slate", 0xc9b08c
    CREAM, ROSE, OCHRE, WHITE = 0xfff0d6, 0xf0c4a8, 0xf2cf8e, 0xffffff
    stone, plaster = "UnevenBrick", "Plaster"
    houses = [
        (0.0, -2.35, -quarter, 6, 10, (stone, plaster), BLUE, WHITE, dict(door="side", dormers=2)),
        (-3.75, 1.75, quarter, 4, 6, (stone, plaster), RED, CREAM, {}),
        (-3.7, -1.55, quarter, 4, 6, (plaster, plaster), BROWN, OCHRE, {}),
        (-5.75, 1.75, -quarter, 4, 4, (stone, plaster), BLUE, ROSE, {}),
        (3.95, 1.75, -quarter, 4, 6, (stone, plaster, plaster), RED, OCHRE, {}),
        (4.2, -1.35, -quarter, 4, 6, (plaster, plaster), BLUE, CREAM, {}),
        (6.55, 0.95, -quarter - 0.35, 4, 6, (stone,), BROWN, WHITE, {}),
        (-7.75, 1.75, 2.9, 4, 6, (stone,), RED, WHITE, {}),
        (-4.35, -3.65, 0.35, 4, 6, (stone, plaster), RED, WHITE, {}),
        (-7.9, -2.2, 1.2, 4, 6, (stone, plaster), BROWN, CREAM, {}),
        (-2.35, -7.15 + 0.15, 0.1, 4, 4, (stone,), BLUE, OCHRE, {}),
        (6.3, -3.3, -0.5, 6, 8, (stone, plaster), RED, ROSE, dict(dormers=1)),
        (1.95, -6.6, -0.25, 4, 6, (stone,), RED, CREAM, {}),
    ]
    kit = Kit(f"{src}/kit")
    ground = lambda x, z: float(height(np.float64(x), np.float64(z)))
    plots = []
    for x, z, a, wide, deep, floors, roof, wall, more in houses:
        c, q = np.cos(a), np.sin(a)
        corners = [(x + u * c + v * q, z - u * q + v * c) for u in (-wide * s / 2, wide * s / 2) for v in (-deep * s / 2, deep * s / 2)]
        plots.append((x, z, a, wide * s / 2, deep * s / 2))
        y = max(ground(*p) for p in corners); deepest = min(ground(*p) for p in corners)
        at = move(x, y + 0.02, z) @ turn_y(a) @ grow(s)
        if y - deepest > 0.01:
            h = (y - deepest + 0.15) / s
            kit.parts.setdefault(("stone", 0xffffff), []).append(box((-wide / 2 - 0.1, -h, -deep / 2 - 0.1), (wide / 2 + 0.1, 0.08, deep / 2 + 0.1)).at(at))
        tints = {"RoundTiles": roof, "Plaster": wall}
        kit.house(at, wide, deep, floors, tints, rng, **more)
    # The bell tower stands at the town hall's end.
    tx, tz = 0.0, -4.55
    kit.house(move(tx, ground(tx, tz), tz) @ grow(s), 4, 4, (stone, stone, plaster, plaster), {"RoundTiles": BLUE}, rng, tower=True)
    plots.append((tx, tz, 0, 0.66, 0.66))

    def place(name, x, z, a, tints={}, k=s, share=1.0): kit.put(name, move(x, ground(x, z), z) @ turn_y(a) @ grow(k), tints, share)
    place("Prop_Wagon", 1.55, 2.0, 2.2, share=0.5); place("Prop_Wagon", 5.1, -0.05, 1.4, share=0.5); place("Prop_Wagon", -5.4, -0.95, -1.9, share=0.5)
    for x, z in ((-2.3, 3.05), (-2.62, 3.2), (-2.4, 3.36), (3.2, 3.2), (3.55, 3.28), (2.9, 3.0), (-4.6, 3.05), (-4.95, 3.2), (4.6, 3.1)):
        place("Prop_Crate", x, z, rng.random(), k=0.24, share=0.6)
    kit.put("Prop_Crate", move(-2.5, ground(-2.5, 3.2) + 0.255, 3.2) @ turn_y(0.4) @ grow(0.24), {}, 0.6)
    for x, z, a, n in ((-8.9, 0.75, 0.0, 3), (7.2, -5.2, 0.4, 4), (-6.1, -7.3, 0.15, 4), (-9.0, -4.3, -0.5, 3), (5.4, 2.2, 0.2, 2)):
        for i in range(n):
            px, pz = x + i * 2 * s * np.cos(a), z - i * 2 * s * np.sin(a)
            if land.inside(px, pz, 0.35): place("Prop_WoodenFence_Single" if i == 0 else "Prop_WoodenFence_Extension1", px, pz, a)

    pages = {}
    page0 = lambda name: pages.setdefault(rects[name][0], [])

    def prop(parts, name, x, z, a, size):
        chosen = [p for p in parts if p.material == name]
        lo = np.min([p.geo.lo for p in chosen], 0); hi = np.max([p.geo.hi for p in chosen], 0)
        k = size / max(hi[0] - lo[0], hi[2] - lo[2])
        wear(chosen, rects, pages, move(x, ground(x, z), z) @ turn_y(a) @ grow(k) @ move(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
    prop(ruins, "Market_stall", -1.65, 1.5, quarter, 0.85); prop(ruins, "Market_stall", -1.7, 0.45, quarter + 0.1, 0.85)
    prop(ruins, "Market_stall", 1.75, 0.55, -quarter, 0.85); prop(ruins, "Barrel_on_cart", -0.55, 2.85, 0.3, 0.5)
    for x, z in ((2.55, 3.25), (2.75, 3.4), (-3.1, 3.3), (-0.95, 3.3), (4.95, 1.0), (-5.5, 3.2)): prop(fair, "Barrel", x, z, 0, 0.19)
    prop(fair, "Bench", 0.75, 0.25, 0.1, 0.5); prop(fair, "Bench", -0.75, 0.25, -0.1, 0.5)
    wx, wz = 0.0, 1.15
    page0("stone").append(well(rects["stone"][1]).at(move(wx, ground(wx, wz), wz) @ grow(1.25)))
    page0("deck").append(well_roof(rects["deck"][1]).at(move(wx, ground(wx, wz), wz) @ grow(1.25)))

    # The quay: a wall of stone with a kerb, two jetties on piles, ships alongside.
    y = 0.42; steps = np.arange(x0, x1 + 0.01, 0.57)
    for a, b in zip(steps, steps[1:]):
        page0("stone").append(box((a, -0.9, quay_z - 0.1), (b, y + 0.02, quay_z + 0.12)).in_rect(rects["stone"][1]))
        page0("stone").append(box((a + 0.01, y, quay_z - 0.12), (b - 0.01, y + 0.07, quay_z + 0.16)).in_rect(rects["stone"][1]))
    for x, long in ((-3.4, 2.9), (2.2, 2.5)):
        for i in range(int(long / 0.14)):
            z = quay_z + 0.1 + i * 0.14
            page0("deck").append(box((x - 0.36, 0.26, z), (x + 0.36, 0.30, z + 0.125)).in_rect(rects["deck"][1]))
        for i in range(int(long / 0.7) + 1):
            for side in (-0.33, 0.33):
                page0("deck").append(cone(0.05, 0.045, -0.9, 0.44, 7).at(move(x + side, 0, quay_z + 0.3 + i * 0.68)).in_rect(rects["deck"][1]))
    assert rects["sail"][0] == rects["deck"][0], "a ship wears one picture"
    fleet = [(join(ship(rects["deck"][1], rects["sail"][1])), [(-2.35, 5.6, 0.04, 1.0), (3.45, 5.35, -0.05, 0.85)]),
             (rowing_boat(rects["deck"][1]), [(-4.55, 4.6, 0.3, 0.42), (1.2, 4.35, 1.4, 0.42), (6.9, 3.3, -0.7, 0.42), (-7.6, 5.6, 2.2, 0.42)])]

    for (material, tint), geos in kit.parts.items():
        if material in ("MetalOrnaments", "RedBrick", "Brick", "stone"):
            for g in geos: page0(material).append(Geo(g.p, g.n, np.where(g.u > 1, g.u % 1, g.u), g.f).in_rect(rects[material][1]))

    standing = [g for v in pages.values() for g in v] + [g for v in kit.parts.values() for g in v]
    paint.shade_under(standing + [geo.at(move(x, 0, z) @ turn_y(a) @ grow(k)) for geo, places in fleet for x, z, a, k in places])
    free = blur(paint.feet, 11) < 0.02
    woods = paint.noise(4, 2)

    def texel(x, z): return (min(paint.h - 1, int((z / land.hz * 0.5 + 0.5) * paint.h)), min(paint.w - 1, int((x / land.hx * 0.5 + 0.5) * paint.w)))

    def allowed(x, z):
        if not free[texel(x, z)] or ground(x, z) < 0.28: return 0
        if min(float(to_line(x, z, l)) - r for l, r in roads) < 0.3 or (abs(x) < 3.1 and -1.2 < z) or (x0 - 0.3 < x < x1 + 0.3 and z > 2.2): return 0
        for a, b, turn, hw, hd in plots:
            c, q = np.cos(turn), np.sin(turn)
            if abs((x - a) * c - (z - b) * q) < hw + 0.42 and abs((x - a) * q + (z - b) * c) < hd + 0.42: return 0
        edge = max(abs(x) / land.hx, abs(z) / land.hz)
        return float(np.clip(smooth(0.46, 0.6, woods[texel(x, z)]) * 0.7 + smooth(0.6, 0.95, edge) * 0.6 + 0.06, 0, 1))
    spots = scatter(rng, land, 105, 0.5, allowed)
    trees = plant(rng, land, spots, {k: v[1] for k, v in rects.items()}, lambda x, z: float(np.clip(0.25 - z * 0.09, 0.02, 0.9)))
    rocks = [boulder(rng, rects["rock"][1]).at(move(x, ground(x, z), z) @ turn_y(rng.random() * 6.28) @ grow(rng.uniform(0.07, 0.2)))
             for x, z in scatter(rng, land, 26, 0.5, lambda x, z: 1.0 if (x < x0 - 0.4 or x > x1 + 0.6) and -0.35 < ground(x, z) < 0.24 else 0)]
    page0("rock").append(join(rocks)); page0("leaf_a").append(trees); paint.shade_under([trees])
    page0("soil").append(sides(land, BASE, rects["soil"][1], rects["resin"][1], rects["frame"][1]))

    pic = w.picture(paint.picture(), 84)
    pics = [w.picture(p, 86) for p in pictures]
    files = {"WoodTrim": 1024, "RockTrim": 512, "Plaster": 512, "UnevenBrick": 512, "RoundTiles": 1024}
    tiles = np.asarray(Image.open(f"{src}/kit/T_RoundTiles_BaseColor.png").convert("RGB").resize((512, 512), Image.LANCZOS), np.float32)
    slate = np.clip(tiles.mean(-1, keepdims=True) * (0.62, 0.76, 0.98) * 0.95 + 0.06 * tiles, 0, 255)
    own = {k: w.picture(Image.open(f"{src}/kit/T_{k}_BaseColor.png").convert("RGB").resize((n, n), Image.LANCZOS), 88) for k, n in files.items()}
    own["Slate"] = w.picture(Image.fromarray(slate.astype(np.uint8)), 88)
    w.part(land.ground(), pic, 0.93, "ground")
    for page, geos in sorted(pages.items()): w.part(join(geos), pics[page], 0.82)
    for (material, tint), geos in sorted(kit.parts.items()):
        if material in own: w.part(join(geos), own[material], 0.72 if material in ("RoundTiles", "Slate") else 0.86, tint=tint)
        elif material == "WindowGlass": w.part(join(geos), -1, 0.12, "solid", 0x46627a)
    bed, half = land.bed_picture(); w.water(land.water(), bed, half, level)
    for geo, places in fleet: w.afloat(geo, pics[rects["deck"][0]], 0.82, places)
    for window in kit.windows: w.window(*window, "bare")
    for x, z, r in ((0.0, 1.5, 3.6), (-4.2, 3.0, 3.2), (4.6, 2.7, 3.2), (-5.6, -3.0, 3.2)): w.light(x, ground(x, z) + 0.95, z, r)
    solid = [g for v in pages.values() for g in v] + [g for v in kit.parts.values() for g in v]
    walk = lambda line: [(x, ground(x, z), z) for x, z in detour([p for p in line if land.inside(*p, 0.5)], solid, height)]
    w.path(walk(west), 2); w.path(walk(north), 4); w.path(walk(east), 2)
    w.path(walk([(-5.8, 2.75), (-2.2, 2.7), (-0.4, 2.2), (1.2, 2.6), (4.9, 2.75)]), 4); w.path(walk([(-1.1, 2.0), (-1.05, 0.4), (0.0, -0.1), (1.1, 0.5), (0.9, 1.9)]), 3)
    w.close()


def sail_picture(size=128):
    """Canvas in broad stripes."""
    x = np.arange(size) / size; band = (np.floor(x * 6) % 2)[None, :, None]
    c = np.array([232, 218, 188]) * (1 - band) + np.array([176, 58, 44]) * band
    return Image.fromarray((np.broadcast_to(c, (size, size, 3)) * (0.88 + 0.12 * np.cos(np.linspace(0, 9, size)))[:, None, None]).clip(0, 255).astype(np.uint8))


def loft(rows, rect, both=True):
    """A skin over rows of points, each row running from one end of the ship to the other."""
    out = []
    for r0, r1 in zip(rows, rows[1:]):
        for i in range(len(r0) - 1):
            uv = ((i % 4 / 4, 1), (i % 4 / 4 + 0.25, 1), (i % 4 / 4 + 0.25, 0), (i % 4 / 4, 0))
            q = [r0[i], r0[i + 1], r1[i + 1], r1[i]]
            out.append(quad(*q, uv))
            if both: out.append(quad(q[1], q[0], q[3], q[2], uv))
    return join([g for g in out if np.isfinite(g.n).all()]).in_rect(rect)


def ship(wood, canvas):
    """A small cog along z, bow to +z, about 2.4 units long: hull, castles, mast and a striped sail."""
    t = np.linspace(-1, 1, 13); out = []
    beam = 0.42 * np.sqrt(np.clip(1 - np.abs(t) ** 2.6, 0, 1)) + 0.02
    beam[0] = 0.24
    sheer = 0.40 + 0.20 * t ** 2 + 0.05 * (t < -0.55)
    z = t * 1.15
    for s in (-1, 1):
        rows = [[(s * beam[i] * k, h * sheer[i] + (1 - h) * -0.16, z[i] * (0.86 + 0.14 * h)) for i in range(13)] for k, h in ((0.05, 0.0), (0.72, 0.18), (0.98, 0.5), (1.0, 1.0))]
        out.append(loft(rows, wood))
        out.append(loft([[(s * beam[i] * 1.05, sheer[i] - 0.05, z[i]) for i in range(13)], [(s * beam[i] * 1.05, sheer[i] + 0.02, z[i]) for i in range(13)]], wood))
    out.append(loft([[(-beam[i] * 0.98, 0.30, z[i]) for i in range(13)], [(beam[i] * 0.98, 0.30, z[i]) for i in range(13)]], wood))
    out.append(quad((-0.24, -0.1, z[0]), (0.24, -0.1, z[0]), (0.24, sheer[0], z[0]), (-0.24, sheer[0], z[0])).in_rect(wood))
    out.append(quad((0.24, -0.1, z[0]), (-0.24, -0.1, z[0]), (-0.24, sheer[0], z[0]), (0.24, sheer[0], z[0])).in_rect(wood))
    out.append(box((-0.32, 0.60, -1.2), (0.32, 0.64, -0.62)).in_rect(wood))
    for x in (-0.3, 0.3):
        for q in (-1.18, -0.9, -0.64): out.append(box((x - 0.015, 0.3, q - 0.015), (x + 0.015, 0.8, q + 0.015)).in_rect(wood))
        out.append(box((x - 0.015, 0.78, -1.2), (x + 0.015, 0.81, -0.62)).in_rect(wood))
    out.append(cone(0.045, 0.025, 0.2, 2.15, 8).at(move(0, 0, 0.08)).in_rect(wood))
    yard = cone(0.025, 0.018, -0.72, 0.72, 6); yard = Geo(yard.p[:, [1, 0, 2]], yard.n[:, [1, 0, 2]], yard.u, yard.f[:, ::-1])
    out.append(yard.at(move(0, 1.92, 0.13)).in_rect(wood))
    out.append(cone(0.10, 0.12, 1.95, 2.06, 8).at(move(0, 0, 0.08)).in_rect(wood))
    rows = []
    for v in np.linspace(0, 1, 6): rows.append([((u - 0.5) * (1.34 - 0.10 * v), 1.9 - 1.15 * v, 0.15 + 0.26 * np.sin(np.pi * u) * np.sin(np.pi * min(1, v * 0.8 + 0.1))) for u in np.linspace(0, 1, 9)])
    sail = []
    for a, r0 in enumerate(rows[:-1]):
        r1 = rows[a + 1]
        for i in range(8):
            uv = ((i / 8, (a + 1) / 5), ((i + 1) / 8, (a + 1) / 5), ((i + 1) / 8, a / 5), (i / 8, a / 5)); q = [r1[i], r1[i + 1], r0[i + 1], r0[i]]
            sail += [quad(*q, uv), quad(q[1], q[0], q[3], q[2], (uv[1], uv[0], uv[3], uv[2]))]
    return join(out), join(sail).in_rect(canvas)


def rowing_boat(wood):
    t = np.linspace(-1, 1, 9); beam = 0.34 * np.sqrt(np.clip(1 - np.abs(t) ** 2.4, 0, 1)) + 0.01; z = t * 0.95; out = []
    for s in (-1, 1): out.append(loft([[(s * beam[i] * k, h * (0.26 + 0.12 * t[i] ** 2) - (1 - h) * 0.1, z[i]) for i in range(9)] for k, h in ((0.05, 0), (0.75, 0.3), (1, 1))], wood))
    out.append(loft([[(-beam[i] * 0.86, 0.15, z[i]) for i in range(9)], [(beam[i] * 0.86, 0.15, z[i]) for i in range(9)]], wood))
    for q in (-0.4, 0.25): out.append(box((-0.3, 0.17, q - 0.07), (0.3, 0.2, q + 0.07)).in_rect(wood))
    return join(out)


# --- Book ---

def book(src):
    s, level = 0.19, -2.66
    base = move(4.8 * s, -level * s, 0) @ grow(s)
    parts = read_gltf(f"{src}/models/book.glb")
    foot = min(p.geo.lo[1] for p in parts if p.material == "Texture-base")
    w = World("book", src, (foot - level) * s)
    pics = {}
    for p in parts:
        if p.material not in pics: pics[p.material] = w.picture(ImageEnhance.Color(p.image[0].convert("RGB")).enhance(1.4), 92)
    still, falls = [], []
    for p in parts:
        g = p.geo.at(base); pic = pics[p.material]
        if p.node.startswith("Mill-") :
            axis = (0, 1, 0) if "wind" in p.node else (1, 0, 0)
            m = base @ p.matrix; pivot = (g.lo + g.hi) / 2; axis = m[:3, :3] @ np.array(axis, float)
            w.spin(g, pic, 0.85, pivot, axis, 0.63)
        elif p.node.startswith("Waterfall"):
            # The river itself is ours; its two falls stay.
            tri = g.p[g.f]; falls.append(g.keep(tri[..., 1].mean(1) < -0.03)); river = p.geo
        elif p.material == "Texture-base-gloss-jpg":
            tri = g.p[g.f]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); lit = n[:, 1] < 0.7 * np.linalg.norm(n, axis=1)
            glass = g.keep(lit); w.part(glass, pic, 0.3); falls.append(g.keep(~lit))
            for pane in pieces(glass):
                n = pane.n.mean(0); n /= np.linalg.norm(n); size = pane.hi - pane.lo
                w.window((pane.lo + pane.hi) / 2 + n * 0.02, n, np.hypot(size[0], size[2]), size[1], "leaded" if len(pane.f) < 5 else "arched")
        elif p.material == "Book-tittle": w.part(g, pic, 0.7)
        else: still.append(g)
    w.part(join(still), pics["Texture-base"], 0.88)
    w.part(join(falls), pics["Texture-base-gloss-jpg"], 0.18)
    # Water where the river was drawn, on a fine grid, and its bed.
    g = river.at(base); tri = g.p[g.f]; flat = tri[np.abs(tri[..., 1]).max(1) < 0.03]
    half = 7.2; n = 720
    img = Image.new("L", (n, n), 0); draw = ImageDraw.Draw(img); spot = lambda v: (v / half * 0.5 + 0.5) * n
    for t in flat: draw.polygon([(spot(q[0]), spot(q[2])) for q in t], fill=255)
    wet = np.asarray(img, np.float32) / 255; inner = blur(wet, 14)
    c = (np.arange(n) + 0.5) / n * 2 * half - half
    small = np.asarray(Image.fromarray((np.where(wet > 0.5, -1.1 * np.clip(inner * 1.6 - 0.7, 0.05, 1), 0.3)).astype(np.float32), "F").resize((128, 128), Image.BILINEAR))
    v = np.round((small + 4) / 8 * 65535).astype(np.uint32)
    bed = Image.fromarray(np.stack([v >> 8, v & 255, np.zeros_like(v)], -1).astype(np.uint8))
    x0, x1, z0, z1 = flat[..., 0].min(), flat[..., 0].max(), flat[..., 2].min(), flat[..., 2].max()
    step = 0.09; nx, nz = round((x1 - x0) / step), round((z1 - z0) / step)
    xs, zs = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1))
    ids = np.arange((nx + 1) * (nz + 1)).reshape(nz + 1, nx + 1)
    at = lambda q: np.clip((spot(q)).astype(int), 0, n - 1)
    has = wet[at(zs), at(xs)] > 0.5
    keep = has[:-1, :-1] | has[1:, :-1] | has[:-1, 1:] | has[1:, 1:]
    a, b, c2, d = ids[:-1, :-1][keep], ids[:-1, 1:][keep], ids[1:, 1:][keep], ids[1:, :-1][keep]
    f = np.concatenate([np.stack([a, d, c2], -1), np.stack([a, c2, b], -1)])
    p = np.stack([xs, np.zeros_like(xs), zs], -1).reshape(-1, 3); uv = np.zeros((len(p), 2)); uv[:, 0] = step
    sheet = Geo(p, np.tile([0.0, 1, 0], (len(p), 1)), uv, f).keep(np.ones(len(f), bool)); w.water(sheet, bed, half, 0.0)
    # Under the river the model has bare page, so lay a bed over it.
    w.part(sheet.at(move(0, -0.08, 0)), -1, 0.9, "ground", 0x3f8f9c)
    # In the castle's court, before its gate, in the farm's yard and before the mill.
    for x, z, r in ((-2.7, -3.0, 2.6), (-2.7, -0.6, 2.4), (3.4, -0.9, 2.6), (1.9, 4.2, 2.6)): w.light(x, 0.25, z, r)
    w.close()


def turning(w, parts, rects, pics, at, local_axis, speed):
    m = at @ parts[0].matrix
    pivot = m[:3, 3]; axis = m[:3, :3] @ np.asarray(local_axis, float)
    w.spin(join([p.geo.at(at).in_rect(rects[p.key][1]) for p in parts]), pics[rects[parts[0].key][0]], 0.82, pivot, axis, speed)


def bridge_height(x, x0, x1, foot, rise=0.24):
    t = np.clip((x - x0) / (x1 - x0), 0, 1); return foot + rise * np.sin(np.pi * t)


def bridge(a, b, width, foot, rect):
    """A humped stone bridge with one arch, along x."""
    x0, x1 = a[0], b[0]; zc = (a[1] + b[1]) / 2; n = 18; out = []
    xs = np.linspace(x0, x1, n + 1)
    top = np.array([bridge_height(x, x0, x1, foot) for x in xs])
    mid, span = (x0 + x1) / 2, (x1 - x0) * 0.33
    under = np.array([(-0.35 + 0.66 * np.sqrt(max(0, 1 - ((x - mid) / span) ** 2))) if abs(x - mid) < span else -0.6 for x in xs])
    wall = 0.13
    def panel(z, face):
        for i in range(n):
            u0, u1 = (i % 4) / 4, (i % 4 + 1) / 4
            uv = ((u0, 0.9), (u1, 0.9), (u1, 0.1), (u0, 0.1))
            p = [(xs[i], under[i], z), (xs[i + 1], under[i + 1], z), (xs[i + 1], top[i + 1] + wall, z), (xs[i], top[i] + wall, z)]
            out.append(quad(*p, uv) if face > 0 else quad(p[1], p[0], p[3], p[2], uv))
    zf, zb, t = zc + width / 2, zc - width / 2, 0.1
    panel(zf, 1); panel(zb, -1); panel(zf - t, -1); panel(zb + t, 1)
    for i in range(n):
        u0, u1 = (i % 4) / 4, (i % 4 + 1) / 4
        uv = ((u0, 0.95), (u1, 0.95), (u1, 0.05), (u0, 0.05))
        def flat(y0, y1, z0, z1): out.append(quad((xs[i], y0, z1), (xs[i + 1], y1, z1), (xs[i + 1], y1, z0), (xs[i], y0, z0), uv))
        flat(top[i], top[i + 1], zb + t, zf - t)
        flat(top[i] + wall, top[i + 1] + wall, zf - t, zf); flat(top[i] + wall, top[i + 1] + wall, zb, zb + t)
        out.append(quad((xs[i + 1], under[i + 1], zf), (xs[i], under[i], zf), (xs[i], under[i], zb), (xs[i + 1], under[i + 1], zb), uv))
    for x, s in ((x0, -1), (x1, 1)):
        for z in (zf - t, zb):
            g = box((x - 0.07, foot - 0.3, z - 0.02), (x + 0.07, foot + 0.24, z + t + 0.02)); out.append(g)
    return join(out).in_rect(rect)


def well(rect):
    out = []
    for r0, r1, y0, y1 in ((0.25, 0.23, -0.05, 0.24), (0.17, 0.17, 0.24, 0.05)):
        out.append(cone(r0, r1, y0, y1, 12) if y1 > y0 else inner_ring(r1, y1, y0, 12))
    a = np.arange(13) / 12 * 2 * np.pi
    for i in range(12):
        c0, s0, c1, s1 = np.cos(a[i]), np.sin(a[i]), np.cos(a[i + 1]), np.sin(a[i + 1])
        out.append(quad((0.23 * c1, 0.24, 0.23 * s1), (0.23 * c0, 0.24, 0.23 * s0), (0.17 * c0, 0.24, 0.17 * s0), (0.17 * c1, 0.24, 0.17 * s1), ((0, 0.2), (0.2, 0.2), (0.2, 0), (0, 0))))
        out.append(Geo([(0, 0.08, 0), (0.17 * c1, 0.08, 0.17 * s1), (0.17 * c0, 0.08, 0.17 * s0)], [(0, 1, 0)] * 3, [(0.01, 0.01)] * 3, [[0, 1, 2]]))
    return join(out).in_rect(rect)


def inner_ring(r, y0, y1, n):
    g = cone(r, r, y0, y1, n); return Geo(g.p, -g.n, g.u, g.f[:, ::-1])


def well_roof(rect):
    out = [box((s * 0.21 - 0.02, 0.1, -0.02), (s * 0.21 + 0.02, 0.62, 0.02)) for s in (-1, 1)]
    out.append(box((-0.21, 0.46, -0.015), (0.21, 0.49, 0.015)))
    for s in (-1, 1):
        a, b, c, d = (-0.3 * s, 0.56, 0.22 * s), (0.3 * s, 0.56, 0.22 * s), (0.3 * s, 0.74, 0), (-0.3 * s, 0.74, 0)
        out += [quad(a, b, c, d), quad(b, a, d, c)]
    return join(out).in_rect(rect)


def fence(land, pts, rect):
    out = []
    for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
        n = max(1, round(np.hypot(x1 - x0, z1 - z0) / 0.42)); a = -np.arctan2(z1 - z0, x1 - x0)
        for i in range(n + 1):
            x, z = x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n
            if not land.inside(x, z, 0.1): continue
            y = float(land.height(np.float64(x), np.float64(z))); at = move(x, y, z) @ turn_y(a)
            out.append(box((-0.025, -0.05, -0.025), (0.025, 0.25, 0.025)).at(at))
            if i < n:
                for h in (0.1, 0.19): out.append(box((0, h, -0.012), (0.43, h + 0.032, 0.012)).at(at))
    return join(out).in_rect(rect)


WORLDS = {"village": village, "town": town, "book": book}

if __name__ == "__main__":
    for name in sys.argv[2:] or list(WORLDS): WORLDS[name](sys.argv[1])
