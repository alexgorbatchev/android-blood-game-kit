"""The ground of a tabletop model: a slab of land with rounded corners, cut sides and a wooden frame."""
import numpy as np
from PIL import Image, ImageDraw
from kit import Geo, blur, join, noise, smooth, tile


class Land:
    def __init__(self, half_x, half_z, corner, height, level=None, cells=(150, 134)):
        self.hx, self.hz, self.r, self.height, self.level = half_x, half_z, corner, height, level
        nx, nz = cells
        u, v = np.meshgrid(np.linspace(-1, 1, nx + 1), np.linspace(-1, 1, nz + 1))
        self.x, self.z = self.rounded(u * half_x, v * half_z)
        self.y = height(self.x, self.z)
        self.nx, self.nz = nx, nz

    def rounded(self, x, z):
        """Moves the points of a rectangle into one with round corners."""
        cx, cz = self.hx - self.r, self.hz - self.r
        qx, qz = np.maximum(np.abs(x) - cx, 0), np.maximum(np.abs(z) - cz, 0)
        k = np.maximum(qx, qz) / np.maximum(np.hypot(qx, qz), 1e-9)
        return (np.where(qx > 0, np.sign(x) * (cx + qx * k), x), np.where(qz > 0, np.sign(z) * (cz + qz * k), z))

    def inside(self, x, z, margin=0.0):
        qx, qz = np.maximum(np.abs(x) - self.hx + self.r, 0), np.maximum(np.abs(z) - self.hz + self.r, 0)
        return np.hypot(qx, qz) < self.r - margin

    def cells(self, mask=None):
        i = np.arange((self.nx + 1) * (self.nz + 1)).reshape(self.nz + 1, self.nx + 1)
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        f = np.stack([np.stack([a, d, c], -1), np.stack([a, c, b], -1)], 2)
        return (f if mask is None else f[mask]).reshape(-1, 3)

    def ground(self):
        e = 0.03
        gx = (self.height(self.x + e, self.z) - self.height(self.x - e, self.z)) / (2 * e)
        gz = (self.height(self.x, self.z + e) - self.height(self.x, self.z - e)) / (2 * e)
        n = np.stack([-gx, np.ones_like(gx), -gz], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        uv = np.stack([self.x / self.hx, self.z / self.hz], -1) * 0.5 + 0.5
        return Geo(np.stack([self.x, self.y, self.z], -1), n, uv, self.cells())

    def water(self):
        """The sheet of water, at height 0. `uv[0]` is the distance between its vertices. `uv[1]` is 1 at the
        cut edge, where the waves lie down to meet the side, and 0 from half a unit in."""
        wet = self.y < self.level + 0.05
        any_wet = wet[:-1, :-1] | wet[1:, :-1] | wet[:-1, 1:] | wet[1:, 1:]
        p = np.stack([self.x, np.zeros_like(self.x), self.z], -1).reshape(-1, 3)
        uv = np.zeros((len(p), 2)); uv[:, 0] = 2 * self.hx / self.nx
        qx, qz = np.maximum(np.abs(self.x) - self.hx + self.r, 0), np.maximum(np.abs(self.z) - self.hz + self.r, 0)
        uv[:, 1] = smooth(0.5, 0.0, self.r - np.hypot(qx, qz)).ravel()
        g = Geo(p, np.tile([0.0, 1, 0], (len(p), 1)), uv, self.cells(any_wet))
        return g.keep(np.ones(len(g.f), bool))

    def rim(self):
        """The points round the edge, counter-clockwise from above, without repeats."""
        def ring(a): return np.concatenate([a[-1, :-1], a[:0:-1, -1], a[0, :0:-1], a[:-1, 0]])
        return ring(self.x), ring(self.y), ring(self.z)

    def bed_picture(self, n=128):
        """Height of the bed over the water, 16 bits in red and green for -4..4, on a square of the longer side."""
        half = max(self.hx, self.hz)
        x, z = np.meshgrid(np.linspace(-half, half, n), np.linspace(-half, half, n))
        cx, cz = np.clip(x, -self.hx, self.hx), np.clip(z, -self.hz, self.hz)
        v = np.round((np.clip(self.height(cx, cz) - self.level, -4, 4) + 4) / 8 * 65535).astype(np.uint32)
        return Image.fromarray(np.stack([v >> 8, v & 255, np.zeros_like(v)], -1).astype(np.uint8)), half


def strip(px, pz, y0, y1, n, scale, rect=None):
    """An upright band round a closed line. The texture repeats every `scale` units."""
    out = []; s = 0.0; m = len(px)
    for i in range(m):
        j = (i + 1) % m
        d = float(np.hypot(px[j] - px[i], pz[j] - pz[i]))
        if d < 1e-6: continue
        u0 = (s / scale) % 1.0; u1 = u0 + d / scale; s += d
        if u1 > 1: u0, u1 = u0 - (u1 - 1), 1.0
        lo0, hi0, lo1, hi1 = y0[i], y1[i], y0[j], y1[j]
        if hi0 - lo0 < 1e-4 and hi1 - lo1 < 1e-4: continue
        g = Geo([(px[i], lo0, pz[i]), (px[j], lo1, pz[j]), (px[j], hi1, pz[j]), (px[i], hi0, pz[i])],
                [n[i], n[j], n[j], n[i]], [(u0, 1), (u1, 1), (u1, 0), (u0, 0)], [[0, 1, 2], [0, 2, 3]])
        out.append(g if rect is None else g.in_rect(rect))
    return join(out)


def outward(px, pz):
    tx, tz = np.roll(px, -1) - np.roll(px, 1), np.roll(pz, -1) - np.roll(pz, 1)
    k = np.maximum(np.hypot(tx, tz), 1e-9)
    n = np.stack([-tz / k, np.zeros_like(tx), tx / k], -1)
    return -n if np.mean(n[:, 0] * px + n[:, 2] * pz) < 0 else n


def sides(land, base, soil, resin, wood):
    """Cut earth from the land down to `base`, the water's cut side, and a frame of wood round the foot."""
    x, y, z = land.rim(); n = outward(x, z)
    low = np.full_like(y, base)
    out = [strip(x, z, low, y, n, 2.4, soil)]
    if land.level is not None:
        out.append(strip(x - n[:, 0] * 0.012, z - n[:, 2] * 0.012, np.minimum(y, land.level), np.full_like(y, land.level + 0.02), n, 2.4, resin))
    # The frame: out, up, and back in on top.
    w, top = 0.32, base + 0.42
    ox, oz = x + n[:, 0] * w, z + n[:, 2] * w
    out.append(strip(ox, oz, low, np.full_like(y, top - 0.06), n, 3.0, wood))
    up = np.tile([0.0, 1, 0], (len(x), 1)); slope = (n + up) / np.sqrt(2)
    ix, iz = x + n[:, 0] * (w - 0.06), z + n[:, 2] * (w - 0.06)
    out.append(band(ox, np.full_like(y, top - 0.06), oz, ix, np.full_like(y, top), iz, slope, wood))
    out.append(band(ix, np.full_like(y, top), iz, x, np.full_like(y, top), z, up, wood))
    return join(out)


def band(ax, ay, az, bx, by, bz, n, rect):
    out = []; m = len(ax); s = 0.0
    for i in range(m):
        j = (i + 1) % m
        d = float(np.hypot(ax[j] - ax[i], az[j] - az[i]))
        if d < 1e-6: continue
        u0 = (s / 3.0) % 1.0; u1 = u0 + d / 3.0; s += d
        if u1 > 1: u0, u1 = u0 - (u1 - 1), 1.0
        out.append(Geo([(ax[i], ay[i], az[i]), (ax[j], ay[j], az[j]), (bx[j], by[j], bz[j]), (bx[i], by[i], bz[i])],
                       [n[i], n[j], n[j], n[i]], [(u0, 0.3), (u1, 0.3), (u1, 0.1), (u0, 0.1)], [[0, 1, 2], [0, 2, 3]]).in_rect(rect))
    return join(out)


class Paint:
    """The picture of the ground, painted in layers of real ground textures."""

    def __init__(self, land, textures, size=2048, seed=5):
        self.land, self.dir, self.w = land, textures, size
        self.h = round(size * land.hz / land.hx)
        self.x, self.z = np.meshgrid((np.arange(self.w) + 0.5) / self.w * 2 * land.hx - land.hx,
                                     (np.arange(self.h) + 0.5) / self.h * 2 * land.hz - land.hz)
        self.rng = np.random.default_rng(seed)
        self.y = land.height(self.x, self.z)
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)

    def tex(self, name, size):
        return tile(f"{self.dir}/{name}.jpg", self.w, self.h, 2 * self.land.hx / size)

    def noise(self, cells, octaves=4):
        return noise(self.rng, self.h, self.w, cells, octaves)

    def lay(self, colour, mask):
        m = np.clip(mask, 0, 1)[..., None]
        self.rgb = self.rgb * (1 - m) + colour * m

    def grass(self, dark=(58, 78, 26), light=(134, 148, 58), dry=(168, 152, 78)):
        g = self.tex("leafy_grass", 2.1).mean(-1) * 0.55 + self.tex("forrest_ground_01", 3.3).mean(-1) * 0.45
        g = (g - g.mean()) / g.std()
        t = np.clip(0.42 + 0.17 * g + 1.5 * (self.noise(7) - 0.5), 0, 1)[..., None]
        c = np.array(dark) * (1 - t) + np.array(light) * t
        d = smooth(0.53, 0.68, self.noise(5, 5))[..., None] * 0.5
        self.rgb = (c * (1 - d) + np.array(dry) * (0.8 + 0.4 * t) * d).astype(np.float32)

    def shade_under(self, geos):
        """Darkens the ground round the feet of what stands on it."""
        img = Image.new("L", (self.w, self.h), 0); draw = ImageDraw.Draw(img)
        for g in geos:
            tri = g.p[g.f]; ground = self.land.height(tri[..., 0].mean(1), tri[..., 2].mean(1))
            for t in tri[tri[..., 1].min(1) < ground + 0.45]:
                draw.polygon([((q[0] / self.land.hx * 0.5 + 0.5) * self.w, (q[2] / self.land.hz * 0.5 + 0.5) * self.h) for q in t], fill=255)
        a = np.asarray(img, np.float32) / 255
        self.rgb *= (1 - 0.35 * np.clip(blur(a, 9) * 1.4, 0, 1) - 0.18 * np.clip(blur(a, 34) * 1.3, 0, 1))[..., None]
        self.feet = a

    def picture(self):
        return Image.fromarray(np.clip(self.rgb, 0, 255).astype(np.uint8))


# --- Things that grow and small carpentry ---

def _ball(level=1):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        mid, nf = {}, []
        def half(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                m = v[a] + v[b]; v.append(m / np.linalg.norm(m)); mid[k] = len(v) - 1
            return mid[k]
        for a, b, c in f:
            ab, bc, ca = half(a, b), half(b, c), half(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f)


def leafy_tree(rng, leaves, bark):
    """A trunk under a few lumps of leaves, about one unit high."""
    v, f = _ball(1); out = []
    k = rng.integers(3, 5); a0 = rng.random() * 6.28
    lumps = [(0, 0.70, 0, 0.27)] + [(0.19 * np.cos(a0 + i * 6.28 / k), 0.52 + 0.08 * rng.random(), 0.19 * np.sin(a0 + i * 6.28 / k), 0.2 + 0.05 * rng.random()) for i in range(k)]
    for x, y, z, r in lumps:
        p = v * (r * (0.86 + 0.28 * rng.random((len(v), 1)))) * (1, 0.86, 1) + (x, y, z)
        n = v * 0.7 + (p - (0, 0.5, 0)) * 0.9; n /= np.linalg.norm(n, axis=1, keepdims=True)
        # Seen from above the picture lies flat on the lump, and its dark rim hangs below.
        uv = v[:, [0, 2]] / np.abs(v).sum(1, keepdims=True) * 0.5 + 0.5
        out.append(Geo(p, n, uv, f[:, ::-1] if np.dot(np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]), v[f[0, 0]]) < 0 else f).in_rect(leaves))
    out.append(cone(0.045, 0.03, 0, 0.5, 6).in_rect(bark))
    return join(out)


def cone(r0, r1, y0, y1, segs, jag=None):
    a = np.arange(segs + 1) / segs * 2 * np.pi
    j = np.ones(segs + 1) if jag is None else jag
    lo = np.stack([np.cos(a) * r0 * j, np.full(segs + 1, y0) - (j - 1) * 0.12, np.sin(a) * r0 * j], -1)
    hi = np.stack([np.cos(a) * r1, np.full(segs + 1, y1), np.sin(a) * r1], -1)
    up = (r0 - r1) / (y1 - y0); n = np.stack([np.cos(a), np.full(segs + 1, up), np.sin(a)], -1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv0 = np.stack([a / 6.2832, np.ones(segs + 1)], -1); uv1 = np.stack([a / 6.2832, np.zeros(segs + 1)], -1)
    i = np.arange(segs); m = segs + 1
    f = np.concatenate([np.stack([i, i + m, i + m + 1], -1), np.stack([i, i + m + 1, i + 1], -1)])
    return Geo(np.concatenate([lo, hi]), np.concatenate([n, n]), np.concatenate([uv0, uv1]), f)


def fir_tree(rng, needles, bark):
    out = [cone(0.035, 0.03, 0, 0.22, 5).in_rect(bark)]
    tiers = 4
    for i in range(tiers):
        t = i / tiers
        jag = 0.82 + 0.36 * rng.random(9); jag[-1] = jag[0]
        out.append(cone(0.27 * (1 - t * 0.78), 0.02 if i == tiers - 1 else 0.07 * (1 - t), 0.14 + 0.21 * i, 0.44 + 0.19 * i + (0.0 if i < tiers - 1 else 0.02), 8, jag).in_rect(needles))
    return join(out)


def leaf_picture(rng, dark, light, size=256, flat=False):
    """Clumps of leaves: dark towards the rim, or towards the foot when `flat` is false."""
    y, x = np.mgrid[0:size, 0:size]
    t = np.zeros((size, size), np.float32); shine = noise(rng, size, size, 10, 3)
    for _ in range(size * 9):
        cx, cy, r = rng.integers(size), rng.integers(size), rng.uniform(1.6, 4.2) * size / 256
        x0, x1, y0, y1 = max(0, int(cx - r)), int(cx + r + 2), max(0, int(cy - r)), int(cy + r + 2)
        d = np.hypot(x[y0:y1, x0:x1] - cx, y[y0:y1, x0:x1] - cy)
        t[y0:y1, x0:x1] = np.where(d < r, np.clip(rng.uniform(0.2, 0.95) - 0.12 * d / r, 0, 1), t[y0:y1, x0:x1])
    if flat:
        away = np.abs(x / size - 0.5) + np.abs(y / size - 0.5)
        shape = 1 - smooth(0.16, 0.5, away)
    else:
        shape = np.linspace(1, 0, size)[:, None]
    t = np.clip(0.42 * t + 0.5 * shape + 0.7 * (shine - 0.5), 0, 1)[..., None]
    return Image.fromarray((np.array(dark) * (1 - t) + np.array(light) * t).astype(np.uint8))


def boulder(rng, rect):
    v, f = _ball(1)
    p = v * (0.75 + 0.5 * rng.random((len(v), 1))) * (1, 0.6, 0.85)
    if np.dot(np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]), v[f[0, 0]]) < 0: f = f[:, ::-1]
    tri = p[f]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)
    return Geo(tri.reshape(-1, 3), np.repeat(n, 3, 0), tri.reshape(-1, 3)[:, [0, 2]] * 0.35 + 0.5, np.arange(len(f) * 3)).in_rect(rect)


def soil_picture(rng, textures, size=512):
    """Layers of earth: turf on top, then clay and stones."""
    dirt = np.asarray(Image.open(f"{textures}/dirt_aerial_03.jpg").convert("RGB").resize((size, size)), np.float32)
    rock = np.asarray(Image.open(f"{textures}/aerial_rocks_02.jpg").convert("RGB").resize((size, size)), np.float32)
    v = np.linspace(0, 1, size)[:, None] + 0.10 * (noise(rng, size, size, 6) - 0.5)
    m = (smooth(0.45, 0.62, v) * 0.75)[..., None]
    c = dirt * (0.72, 0.6, 0.5) * (1 - m) + rock * (0.62, 0.55, 0.5) * m
    top = (1 - smooth(0.05, 0.13, v))[..., None]
    c = c * (1 - top) + np.array([60, 66, 26]) * top
    c *= (0.86 + 0.28 * np.sin(v * 34 + 2.0 * noise(rng, size, size, 4)))[..., None] ** 0.6
    return Image.fromarray(np.clip(c, 0, 255).astype(np.uint8))


def resin_picture(size=64):
    t = np.linspace(0, 1, size)[:, None, None]
    return Image.fromarray(np.broadcast_to(np.array([86, 142, 140]) * (1 - t) + np.array([24, 62, 74]) * t, (size, size, 3)).astype(np.uint8))
