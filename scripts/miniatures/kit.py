"""Shapes, textures and files for `bake.py`: reads glTF models, packs their textures into atlases and
writes the packed meshes that `game_render.load_packed_mesh` reads."""
import io, json, os, struct
import numpy as np
from PIL import Image, ImageFilter
import meshoptimizer

CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# --- Matrices (column vectors, y up) ---

def move(x, y, z):
    m = np.eye(4); m[:3, 3] = (x, y, z); return m


def grow(s):
    s = (s, s, s) if np.isscalar(s) else s
    return np.diag([*s, 1.0])


def turn_y(a):
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4); m[0, 0] = c; m[0, 2] = s; m[2, 0] = -s; m[2, 2] = c; return m


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4); m[:3, :3] = r * np.array(n.get("scale", [1, 1, 1])); m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


# --- Geometry ---

class Geo:
    """Triangles with one texture: positions, normals, texture coordinates and indices."""

    def __init__(self, p, n, u, f):
        self.p = np.asarray(p, float).reshape(-1, 3)
        self.n = np.asarray(n, float).reshape(-1, 3)
        self.u = np.asarray(u, float).reshape(-1, 2)
        self.f = np.asarray(f, np.int64).reshape(-1, 3)

    def at(self, m):
        nm = np.linalg.inv(m[:3, :3]).T
        n = self.n @ nm.T
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        f = self.f[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else self.f
        return Geo(self.p @ m[:3, :3].T + m[:3, 3], n, self.u, f)

    def in_rect(self, rect):
        x, y, w, h = rect
        return Geo(self.p, self.n, np.clip(self.u, 0, 1) * (w, h) + (x, y), self.f)

    def keep(self, mask):
        """Only the triangles of `mask`, without the vertices nobody uses."""
        f = self.f[mask]
        used, inv = np.unique(f, return_inverse=True)
        return Geo(self.p[used], self.n[used], self.u[used], inv.reshape(-1, 3))

    def simpler(self, share, error=0.02):
        """About `share` of the triangles, if that changes the shape by no more than `error` of its size."""
        if share >= 1 or len(self.f) < 60:
            return self
        idx = self.f.astype(np.uint32).ravel()
        out = np.zeros_like(idx)
        n = meshoptimizer.simplify(out, idx, np.ascontiguousarray(self.p, np.float32),
                                   target_index_count=int(len(idx) * share) // 3 * 3, target_error=error)
        g = Geo(self.p, self.n, self.u, out[:n])
        return g.keep(np.ones(len(g.f), bool))

    @property
    def lo(self): return self.p.min(0)

    @property
    def hi(self): return self.p.max(0)


def pieces(g):
    """The parts of `g` that do not touch each other."""
    _, same = np.unique(np.round(g.p, 3), axis=0, return_inverse=True)
    f = same.ravel()[g.f]; root = np.arange(f.max() + 1)
    while True:
        low = root[f].min(1); new = root.copy()
        for i in range(3): np.minimum.at(new, f[:, i], low)
        new = new[new]
        if (new == root).all(): break
        root = new
    return [g.keep(root[f[:, 0]] == r) for r in np.unique(root[f[:, 0]])]


def join(geos):
    geos = [g for g in geos if len(g.f)]
    base = np.cumsum([0] + [len(g.p) for g in geos])
    return Geo(np.concatenate([g.p for g in geos]), np.concatenate([g.n for g in geos]),
               np.concatenate([g.u for g in geos]), np.concatenate([g.f + b for g, b in zip(geos, base)]))


def quad(a, b, c, d, uv=((0, 1), (1, 1), (1, 0), (0, 0))):
    """Two triangles, seen from the side where a, b, c, d run counter-clockwise."""
    a, b, c, d = map(np.asarray, (a, b, c, d))
    n = np.cross(b - a, c - a); n = n / max(np.linalg.norm(n), 1e-9)
    return Geo([a, b, c, d], [n] * 4, uv, [[0, 1, 2], [0, 2, 3]])


def box(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    return join([quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
                 quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)),
                 quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)),
                 quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
                 quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))])


# --- glTF ---

class Part:
    def __init__(self, node, material, geo, image, matrix):
        self.node, self.material, self.geo, self.image, self.matrix = node, material, geo, image, matrix


def read_gltf(path):
    """The parts of a `.glb` or `.gltf` in world space, with the picture each one wears."""
    if path.endswith(".glb"):
        b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]
        g, blob = json.loads(b[20:20 + n]), b[28 + n:]
    else:
        g = json.load(open(path)); blob = open(os.path.join(os.path.dirname(path), g["buffers"][0]["uri"]), "rb").read()

    def read(i):
        a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]
        c = WIDTH[a["type"]]; d = np.dtype(CTYPE[a["componentType"]])
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0); step = v.get("byteStride", 0) or d.itemsize * c
        raw = np.frombuffer(blob, np.uint8, step * (a["count"] - 1) + d.itemsize * c, start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], d.itemsize * c), (step, 1))
        return np.frombuffer(rows.tobytes(), d).reshape(-1, c)

    pictures = {}

    def picture(ref):
        if ref is None: return None
        img = g["images"][g["textures"][ref["index"]]["source"]]
        key = img.get("uri", img.get("bufferView"))
        if key not in pictures:
            if "uri" in img:
                pictures[key] = Image.open(os.path.join(os.path.dirname(path), img["uri"]))
            else:
                v = g["bufferViews"][img["bufferView"]]; o = v.get("byteOffset", 0)
                pictures[key] = Image.open(io.BytesIO(blob[o:o + v["byteLength"]]))
        return pictures[key]

    parts = []

    def walk(i, parent):
        n = g["nodes"][i]; m = parent @ node_matrix(n)
        if "mesh" in n:
            for q in g["meshes"][n["mesh"]]["primitives"]:
                a = q["attributes"]; p = read(a["POSITION"]); mat = g["materials"][q["material"]]
                f = read(q["indices"]).reshape(-1, 3) if "indices" in q else np.arange(len(p)).reshape(-1, 3)
                pbr = mat.get("pbrMetallicRoughness", {})
                parts.append(Part(n.get("name", ""), mat.get("name", ""),
                                  Geo(p, read(a["NORMAL"]), read(a["TEXCOORD_0"]), f).at(m),
                                  (picture(pbr.get("baseColorTexture")), picture(mat.get("occlusionTexture"))), m))
        for c in n.get("children", []): walk(c, m)

    for i in g["scenes"][g.get("scene", 0)]["nodes"]: walk(i, np.eye(4))
    return parts


def dress(image, light=1.0):
    """The colours of a part with half of its painted shadows baked in."""
    colour, shade = image
    c = np.asarray(colour.convert("RGB"), np.float32)
    if shade is not None:
        ao = np.asarray(shade.convert("RGB").resize(colour.size), np.float32)[:, :, :1] / 255
        c = c * (0.45 + 0.55 * ao)
    return Image.fromarray(np.clip(c * light, 0, 255).astype(np.uint8))


# --- Atlas ---

class Atlas:
    """Square pictures whose sides are powers of two, packed without gaps on pages of `side` texels."""

    def __init__(self, side=2048):
        self.side, self.items = side, {}

    def add(self, name, image, size):
        self.items[name] = (image, size)

    def pack(self):
        pages, rects, at = [], {}, 0
        unit = 64
        per_page = (self.side // unit) ** 2
        for name, (img, size) in sorted(self.items.items(), key=lambda kv: (-kv[1][1], kv[0])):
            page, slot = divmod(at, per_page)
            at += (size // unit) ** 2
            x = y = 0
            for bit in range(8):
                x |= ((slot >> (2 * bit)) & 1) << bit
                y |= ((slot >> (2 * bit + 1)) & 1) << bit
            if page == len(pages): pages.append(Image.new("RGB", (self.side, self.side), (90, 80, 68)))
            pad = max(2, size // 64)
            inner = np.asarray(img.convert("RGB").resize((size - 2 * pad,) * 2, Image.LANCZOS))
            pages[page].paste(Image.fromarray(np.pad(inner, ((pad, pad), (pad, pad), (0, 0)), "edge")), (x * unit, y * unit))
            s = self.side
            rects[name] = (page, ((x * unit + pad) / s, (y * unit + pad) / s, (size - 2 * pad) / s, (size - 2 * pad) / s))
        return pages, rects


# --- Files ---

def write_mesh(path, g):
    """Twelve bytes a vertex: position and uv as shares of the mesh's box, the normal folded onto a square."""
    lo, size = g.lo, np.maximum(g.hi - g.lo, 1e-6)
    ulo = g.u.min(0); usize = np.maximum(g.u.max(0) - ulo, 1e-6)
    n = g.n / np.maximum(np.abs(g.n).sum(1, keepdims=True), 1e-9)
    e = n[:, [0, 2]].copy()
    under = n[:, 1] < 0
    sign = np.where(e >= 0, 1.0, -1.0)
    e[under] = ((1 - np.abs(e[:, ::-1])) * sign)[under]
    v = np.zeros(len(g.p), dtype=[("p", "<u2", 3), ("n", "u1", 2), ("t", "<u2", 2)])
    v["p"] = np.round((g.p - lo) / size * 65535)
    v["n"] = np.round((e * 0.5 + 0.5) * 254)
    v["t"] = np.round((g.u - ulo) / usize * 65535)
    # Neighbouring triangles next to each other: fewer vertices shaded twice.
    idx = g.f.astype(np.uint32).ravel(); best = np.zeros_like(idx)
    meshoptimizer.optimize_vertex_cache(best, idx, len(idx), len(g.p))
    with open(path, "wb") as f:
        f.write(b"BKM1" + struct.pack("<II", len(v), len(best)))
        f.write(np.concatenate([lo, size, ulo, usize]).astype("<f4").tobytes())
        f.write(v.tobytes()); f.write(best.astype("<u2").tobytes())


def split(g, most=60000):
    """Pieces that 16-bit indices can reach."""
    if len(g.p) <= most: return [g]
    middle = np.median(g.p[g.f][:, :, 0].mean(1))
    left = g.p[g.f][:, :, 0].mean(1) < middle
    return split(g.keep(left), most) + split(g.keep(~left), most)


# --- Pictures and noise ---

def tile(path, width, height, repeat_x, repeat_y=None):
    """A picture repeated over width by height texels."""
    ry = repeat_y or repeat_x * height / width
    img = Image.open(path).convert("RGB")
    cw, ch = max(8, round(width / repeat_x)), max(8, round(height / ry))
    a = np.asarray(img.resize((cw, ch), Image.LANCZOS), np.float32)
    return np.tile(a, (height // ch + 2, width // cw + 2, 1))[:height, :width]


def noise(rng, h, w, cells, octaves=4):
    out = np.zeros((h, w), np.float32); amp, total = 1.0, 0.0
    for _ in range(octaves):
        c = min(cells, 512)
        a = Image.fromarray(rng.random((c + 3, c + 3)).astype(np.float32), "F")
        out += amp * np.asarray(a.resize((w, h), Image.BICUBIC)); total += amp
        amp *= 0.5; cells *= 2
    return out / total


def blur(a, r):
    lo, hi = float(a.min()), float(a.max()) + 1e-6
    img = Image.fromarray(((a - lo) / (hi - lo) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(img, np.float32) / 255 * (hi - lo) + lo


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def to_line(x, z, pts):
    """Distance from each (x, z) to a line through `pts`."""
    best = np.full(np.shape(x), 1e9)
    for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
        dx, dz = x1 - x0, z1 - z0
        t = np.clip(((x - x0) * dx + (z - z0) * dz) / (dx * dx + dz * dz), 0, 1)
        best = np.minimum(best, np.hypot(x - x0 - t * dx, z - z0 - t * dz))
    return best


def curve(pts, steps=10):
    """A smooth line through `pts`."""
    p = np.asarray([pts[0], *pts, pts[-1]], float); out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, steps, endpoint=False):
            out.append(0.5 * (2 * p[i] + (p[i + 1] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t ** 2
                              + (3 * p[i] - p[i - 1] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
    return [tuple(q) for q in out] + [tuple(p[-1])]
