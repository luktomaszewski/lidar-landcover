"""Standalone 3D viewer: one HTML file with the classified cloud and the derived objects embedded.

Layers: thinned point cloud coloured by land cover, terrain surface, building blocks, trees as cones.
No server and no external libraries: open the file in a browser. Drag to rotate, shift-drag or
right-drag to pan, wheel to zoom; the panel switches layers and classes on and off.
"""
from __future__ import annotations

import base64
import gzip
import json

import numpy as np
import rasterio

from .config import Config
from .landcover import LEGEND
from .objects import CELL, CROWN_LEVELS, CROWN_SECTORS, Grids, build_objects
from .reference import OSM_GROUPS, fetch_osm_lines

TERRAIN_STEP = 4            # terrain surface uses every n-th cell of the 1 m grid
TREE_COLOUR = (46, 125, 50)
ROOF_COLOUR, WALL_COLOUR, TRUNK_COLOUR, MAST_COLOUR = (200, 60, 50), (225, 205, 190), (95, 70, 50), (120, 125, 135)


def pack(array: np.ndarray) -> str:
    """Array bytes, gzip-compressed and base64-encoded; the page inflates them with DecompressionStream."""
    return base64.b64encode(gzip.compress(np.ascontiguousarray(array).tobytes(), 6)).decode()


class Mesh:
    """Triangles with a colour per vertex; coordinates relative to the scene centre."""

    def __init__(self) -> None:
        self.pos: list[np.ndarray] = []
        self.col: list[np.ndarray] = []
        self.photo: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.count = 0

    def add(self, pos: np.ndarray, col: np.ndarray | tuple[int, ...], idx: np.ndarray,
            photo: np.ndarray | tuple[int, ...] | list[int] | None = None) -> None:
        """`col` is the land-cover colour, `photo` the colour from aerial photos (defaults to `col`)."""
        self.pos.append(pos.astype(np.float32))
        self.col.append(np.broadcast_to(np.asarray(col, dtype=np.uint8), (len(pos), 3)))
        self.photo.append(np.broadcast_to(np.asarray(col if photo is None else photo, dtype=np.uint8), (len(pos), 3)))
        self.idx.append(idx.astype(np.uint32) + self.count)
        self.count += len(pos)

    def encoded(self) -> dict[str, str | int]:
        if not self.pos:
            return {"pos": "", "col": "", "photo": "", "idx": "", "triangles": 0}
        idx = np.concatenate(self.idx)
        enc = pack
        return {"pos": enc(np.concatenate(self.pos)), "col": enc(np.concatenate(self.col)), "photo": enc(np.concatenate(self.photo)), "idx": enc(idx), "triangles": len(idx) // 3}


def terrain_mesh(g: Grids, centre: tuple[float, float, float]) -> Mesh:
    z = g.terrain[::TERRAIN_STEP, ::TERRAIN_STEP]
    cover = g.ground_cover[::TERRAIN_STEP, ::TERRAIN_STEP]
    rows, cols = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    x, y = g.xy(rows * TERRAIN_STEP, cols * TERRAIN_STEP)
    palette = np.zeros((16, 3), dtype=np.uint8)
    for code, (_, colour) in LEGEND.items():
        palette[code] = colour
    pos = np.column_stack([x.ravel() - centre[0], y.ravel() - centre[1], z.ravel() - centre[2] - 0.15])   # just below the points
    i = (rows[:-1, :-1] * z.shape[1] + cols[:-1, :-1]).ravel()
    w = z.shape[1]
    covered = g.covered[::TERRAIN_STEP, ::TERRAIN_STEP]
    inside = (covered[:-1, :-1] & covered[1:, :-1] & covered[:-1, 1:] & covered[1:, 1:]).ravel()   # no surface outside the data
    i = i[inside]
    idx = np.column_stack([i, i + w, i + 1, i + 1, i + w, i + w + 1]).ravel()
    mesh = Mesh()
    mesh.add(pos, palette[cover.ravel()], idx, g.ground_rgb[::TERRAIN_STEP, ::TERRAIN_STEP].reshape(-1, 3))
    return mesh


def building_mesh(buildings: list[dict], centre: tuple[float, float, float]) -> Mesh:
    """Flat roof faces from roofs.py, each with walls from its edge down to the ground.

    Walls are drawn around every face, not only around the building, so a step between two roof
    levels is closed as well; the walls between faces at equal height are hidden inside.
    """
    mesh = Mesh()
    shift = np.array(centre)
    for b in buildings:
        base = b["ground"] - centre[2]
        for face in b["faces"]:
            lift = np.array([0.0, 0.0, b["ground"]])
            for tri in face["triangles"]:
                mesh.add(tri + lift - shift, ROOF_COLOUR, np.arange(3), face["rgb"])
            ring = face["ring"][:-1] + lift - shift
            n = len(ring)
            floor = ring.copy()
            floor[:, 2] = base
            i = np.arange(n)
            j = (i + 1) % n
            mesh.add(np.vstack([ring, floor]), WALL_COLOUR, np.column_stack([i, j, i + n, j, j + n, i + n]).ravel(),
                     [min(int(v * 1.25) + 25, 255) for v in face["rgb"]])
    return mesh


def tree_mesh(trees: list[dict], centre: tuple[float, float, float], limit: int, seed: int) -> Mesh:
    """A trunk and a crown per tree. The crown follows the radii measured in objects.py: six rings
    between the crown base and the top, eight directions each. Greens vary a little from tree to
    tree so that a forest does not read as one mass.
    """
    mesh = Mesh()
    rng = np.random.default_rng(seed)
    if len(trees) > limit:
        trees = [trees[i] for i in rng.choice(len(trees), limit, replace=False)]
    n, rings = CROWN_SECTORS, len(CROWN_LEVELS)
    angle = (np.arange(n) + 0.5) * 2 * np.pi / n                           # middle of each measured sector
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    i = np.arange(n)
    j = (i + 1) % n
    side = np.column_stack([i, j, i + n, j, j + n, i + n]).ravel()
    crown = np.concatenate([side + k * n for k in range(rings - 1)]
                           + [np.column_stack([i + (rings - 1) * n, j + (rings - 1) * n, np.full(n, rings * n)]).ravel(),      # cap
                              np.column_stack([j, i, np.full(n, rings * n + 1)]).ravel()])                                   # underside
    for t in trees:
        x, y, ground = t["x"] - centre[0], t["y"] - centre[1], t["ground"] - centre[2]
        h, base = t["height"], t["crown_base"]
        depth = h - base
        body = [np.column_stack([x + r * unit[:, 0], y + r * unit[:, 1], np.full(n, ground + base + depth * lv)])
                for lv, r in zip(CROWN_LEVELS, t["profile"], strict=True)]
        tint = 0.8 + 0.35 * rng.random()
        colour = tuple(int(np.clip(c * tint, 0, 255)) for c in TREE_COLOUR)
        mesh.add(np.vstack([*body, [x, y, ground + h], [x, y, ground + base]]), colour, crown, t["rgb"])
        girth = min(0.12 + 0.012 * h, 0.4)
        trunk = [np.column_stack([x + girth * unit[:, 0], y + girth * unit[:, 1], np.full(n, z)]) for z in (ground, ground + base + 0.1 * depth)]
        mesh.add(np.vstack(trunk), TRUNK_COLOUR, side, TRUNK_COLOUR)
    return mesh


def osm_mesh(lines: list[dict], g: Grids, centre: tuple[float, float, float]) -> Mesh:
    """OpenStreetMap lines as flat ribbons lying just above the terrain. A reference to look at
    next to the result; nothing from it enters the classification or the objects."""
    mesh = Mesh()
    for line in lines:
        colour, width = OSM_GROUPS[line["group"]]
        xy = np.asarray(line["xy"], dtype=np.float64)
        along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        if along[-1] < 0.5:
            continue
        steps = np.unique(np.r_[along, np.arange(0.0, along[-1], 4.0)])          # follow the terrain every 4 m
        x, y = np.interp(steps, along, xy[:, 0]), np.interp(steps, along, xy[:, 1])
        rows, cols = ((g.y1 - y) / CELL).astype(np.int64), ((x - g.x0) / CELL).astype(np.int64)
        inside = (rows >= 0) & (rows < g.shape[0]) & (cols >= 0) & (cols < g.shape[1])
        inside[inside] &= g.covered[rows[inside], cols[inside]]
        if inside.sum() < 2:
            continue
        z = np.zeros(len(x))
        z[inside] = g.terrain[rows[inside], cols[inside]] + 0.6
        dx, dy = np.gradient(x), np.gradient(y)
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        ox, oy = -dy / norm * width / 2, dx / norm * width / 2
        pos = np.column_stack([np.r_[x + ox, x - ox] - centre[0], np.r_[y + oy, y - oy] - centre[1], np.r_[z, z] - centre[2]])
        n = len(x)
        i = np.flatnonzero(inside[:-1] & inside[1:])
        mesh.add(pos, colour, np.column_stack([i, i + 1, i + n, i + 1, i + 1 + n, i + n]).ravel(), colour)
    return mesh


def build_viewer(cfg: Config, area: str = "validation", max_points: int = 300_000, max_trees: int = 15_000) -> None:
    rng = np.random.default_rng(cfg.seed)
    points, grids, buildings, trees, masts, _ = build_objects(cfg, area)
    # water, sealed surfaces and railway come from the raster map (rules on a grid, see overlay.py)
    with rasterio.open(cfg.out_dir / f"{area}_landcover_1m.tif") as src:
        raster, to_map = src.read(1), src.transform
    special = np.isin(raster, (1, 9, 10, 11))
    grid_rows, grid_cols = np.indices(grids.shape)
    gx, gy = grids.xy(grid_rows, grid_cols)
    rr = np.clip(((gy - to_map.f) / to_map.e).astype(np.int64), 0, raster.shape[0] - 1)
    cc = np.clip(((gx - to_map.c) / to_map.a).astype(np.int64), 0, raster.shape[1] - 1)
    grids.ground_cover = np.where(special[rr, cc], raster[rr, cc], grids.ground_cover)
    grids.covered |= raster[rr, cc] == 1                                      # draw the surface across open water too
    pr = np.clip(((points.y - to_map.f) / to_map.e).astype(np.int64), 0, raster.shape[0] - 1)
    pc = np.clip(((points.x - to_map.c) / to_map.a).astype(np.int64), 0, raster.shape[1] - 1)
    on_special = np.isin(raster[pr, pc], (1, 9, 10, 11)) & np.isin(points.cover, (5, 6, 7, 8))
    points.cover[on_special] = raster[pr, pc][on_special]
    c = points.cover
    shares = {code: float((c == code).mean()) for code in LEGEND}          # of all points, before thinning
    weight = np.where(np.isin(c, (1, 2)), 4.0, 1.0)                       # rare classes stay readable
    chosen = rng.choice(len(c), min(max_points, len(c)), replace=False, p=weight / weight.sum())
    centre = (float(points.x.mean()), float(points.y.mean()), float(np.percentile(points.z, 2)))
    pos = np.column_stack([points.x[chosen] - centre[0], points.y[chosen] - centre[1], points.z[chosen] - centre[2]]).astype(np.float32)
    meshes = {"terrain": terrain_mesh(grids, centre), "buildings": building_mesh(buildings, centre),
              "trees": tree_mesh(trees, centre, max_trees, cfg.seed)}
    for m in masts:                                                       # a tapering four-sided column, in the buildings layer
        x, y, ground = m["x"] - centre[0], m["y"] - centre[1], m["ground"] - centre[2]
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
        low, high = max(m["width"], 2.0) / 2, 0.4
        column = np.vstack([np.column_stack([x + corners[:, 0] * w, y + corners[:, 1] * w, np.full(4, z)]) for w, z in ((high, ground + m["height"]), (low, ground))])
        i = np.arange(4)
        j = (i + 1) % 4
        meshes["buildings"].add(column, MAST_COLOUR, np.column_stack([i, j, i + 4, j, j + 4, i + 4]).ravel(), MAST_COLOUR)
    try:                                                                  # reference layer; the viewer works without it
        osm = fetch_osm_lines(cfg, area, (float(points.x.min()), float(points.y.min()), float(points.x.max()), float(points.y.max())))
    except SystemExit as error:
        print(f"OpenStreetMap layer left out: {error}", flush=True)
        osm = []
    meshes["osm"] = osm_mesh(osm, grids, centre)
    meta = {
        "title": f"{area} area, {cfg.series} {cfg.year}",
        "count": len(pos),
        "radius": float(np.hypot(pos[:, 0], pos[:, 1]).max()),
        "legend": [{"code": code, "name": name, "colour": list(colour), "share": shares[code]} for code, (name, colour) in LEGEND.items()],
        "layers": [{"key": "terrain", "name": "terrain surface"}, {"key": "buildings", "name": f"buildings ({len(buildings)}) and masts ({len(masts)})"},
                   {"key": "trees", "name": f"trees ({min(len(trees), max_trees)} of {len(trees)})"},
                   {"key": "osm", "name": "OpenStreetMap, for comparison (not used by the model)", "off": True}],
        "cell": CELL * TERRAIN_STEP,
    }
    data = {key: mesh.encoded() for key, mesh in meshes.items()}
    html = (TEMPLATE.replace("__META__", json.dumps(meta)).replace("__MESHES__", json.dumps(data))
            .replace("__POS__", pack(pos)).replace("__CLS__", pack(c[chosen].astype(np.uint8))).replace("__RGB__", pack(points.rgb[chosen])))
    path = cfg.out_dir / f"{area}_viewer.html"
    path.write_text(html)
    print(f"{len(pos):,} points, {len(buildings)} buildings, {min(len(trees), max_trees)} trees -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Land cover point cloud</title>
<style>
  html, body { margin: 0; height: 100%; background: #14171c; color: #e6e6e6; font: 13px/1.4 system-ui, sans-serif; overflow: hidden; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  #panel { position: fixed; top: 12px; left: 12px; background: rgba(20, 23, 28, .85); padding: 10px 12px; border-radius: 6px; max-width: 290px; }
  #panel h1 { font-size: 14px; margin: 0 0 6px; }
  label.row { display: flex; align-items: center; gap: 6px; cursor: pointer; padding: 1px 0; }
  .swatch { width: 12px; height: 12px; border-radius: 2px; flex: none; }
  .share { margin-left: auto; opacity: .65; padding-left: 8px; }
  .ctl { display: flex; align-items: center; gap: 8px; margin-top: 6px; }
  .ctl input { flex: 1; }
  #help { opacity: .6; margin-top: 8px; font-size: 12px; }
  hr { border: 0; border-top: 1px solid #3a3f47; margin: 6px 0; }
</style></head><body>
<canvas id="c"></canvas>
<div id="panel"><h1 id="title"></h1><div id="layers"></div><hr>
  <label class="row"><input type="radio" name="mode" value="0" checked><span>colour by land cover</span></label>
  <label class="row"><input type="radio" name="mode" value="1"><span>colour from aerial photos</span></label><hr><div id="legend"></div>
  <div class="ctl"><span>point size</span><input id="size" type="range" min="1" max="6" step="0.5" value="2"></div>
  <div class="ctl"><span>height &times;</span><input id="zscale" type="range" min="1" max="5" step="0.5" value="1"></div>
  <div id="help">drag: rotate &middot; shift-drag or right-drag: pan &middot; wheel: zoom<br>
    OpenStreetMap layer: pink buildings, white roads, black railways, cyan water, yellow power lines. &copy; OpenStreetMap contributors</div></div>
<script>
(async () => {
const META = __META__;
const MESHES = __MESHES__;
const bytes = async s => { const raw = Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
  return new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()); };
const pos = new Float32Array((await bytes("__POS__")).buffer);
const cls = await bytes("__CLS__");
const rgb = await bytes("__RGB__");
let photo = 0;
const canvas = document.getElementById("c");
const gl = canvas.getContext("webgl", {antialias: true});
gl.getExtension("OES_element_index_uint"); gl.getExtension("OES_standard_derivatives");
const vs = `attribute vec3 p; attribute float k; attribute vec3 ph; uniform mat4 m; uniform float size, zs, photo; uniform vec3 pal[16]; uniform float on[16]; varying vec3 col; varying float vis;
  void main(){ int i = int(k + 0.5); vec3 c = vec3(1.0); float v = 0.0;
    for (int j = 0; j < 16; j++) { if (j == i) { c = pal[j]; v = on[j]; } }
    col = mix(c, ph, photo); vis = v; gl_Position = m * vec4(p.x, p.y, p.z * zs, 1.0); gl_PointSize = v > 0.5 ? size : 0.0; }`;
const fs = `precision mediump float; varying vec3 col; varying float vis; void main(){ if (vis < 0.5) discard; gl_FragColor = vec4(col, 1.0); }`;
function shader(type, src){ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const prog = gl.createProgram(); gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog);
const make = (data, target) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; };
const pointPos = make(pos, gl.ARRAY_BUFFER), pointCls = make(Float32Array.from(cls), gl.ARRAY_BUFFER), pointRgb = make(rgb, gl.ARRAY_BUFFER);
// meshes: flat shading from screen-space derivatives, so no normals need to be stored
const mvs = `attribute vec3 p; attribute vec3 c; attribute vec3 ph; uniform mat4 m; uniform float zs, photo; varying vec3 col; varying vec3 wp;
  void main(){ vec3 q = vec3(p.x, p.y, p.z * zs); col = mix(c, ph, photo); wp = q; gl_Position = m * vec4(q, 1.0); }`;
const mfs = `#extension GL_OES_standard_derivatives : enable
  precision mediump float; varying vec3 col; varying vec3 wp;
  void main(){ vec3 n = normalize(cross(dFdx(wp), dFdy(wp))); float l = 0.55 + 0.45 * abs(dot(n, normalize(vec3(0.4, 0.3, 0.85))));
    gl_FragColor = vec4(col * l, 1.0); }`;
const mprog = gl.createProgram(); gl.attachShader(mprog, shader(gl.VERTEX_SHADER, mvs)); gl.attachShader(mprog, shader(gl.FRAGMENT_SHADER, mfs)); gl.linkProgram(mprog);
const layers = {points: {on: true}};
for (const item of META.layers) { const d = MESHES[item.key]; if (!d.triangles) continue;
  layers[item.key] = {on: !item.off, pos: make(new Float32Array((await bytes(d.pos)).buffer), gl.ARRAY_BUFFER), col: make(await bytes(d.col), gl.ARRAY_BUFFER),
    photo: make(await bytes(d.photo), gl.ARRAY_BUFFER), idx: make(new Uint32Array((await bytes(d.idx)).buffer), gl.ELEMENT_ARRAY_BUFFER), n: d.triangles * 3}; }
const layerBox = document.getElementById("layers");
for (const item of [{key: "points", name: "point cloud"}, ...META.layers]) { if (!layers[item.key]) continue;
  const row = document.createElement("label"); row.className = "row"; row.innerHTML = `<input type="checkbox" ${layers[item.key].on ? "checked" : ""}><span>${item.name}</span>`;
  row.querySelector("input").onchange = e => { layers[item.key].on = e.target.checked; draw(); }; layerBox.appendChild(row); }
const pal = new Float32Array(48).fill(1), on = new Float32Array(16).fill(0);
document.getElementById("title").textContent = META.title + " – " + META.count.toLocaleString() + " points";
const legend = document.getElementById("legend");
for (const item of META.legend) {
  pal.set(item.colour.map(v => v / 255), item.code * 3); on[item.code] = 1;
  const row = document.createElement("label"); row.className = "row";
  row.innerHTML = `<input type="checkbox" checked><span class="swatch" style="background:rgb(${item.colour})"></span><span>${item.name}</span><span class="share">${(100 * item.share).toFixed(1)}%</span>`;
  row.querySelector("input").onchange = e => { on[item.code] = e.target.checked ? 1 : 0; draw(); };
  legend.appendChild(row);
}
// camera: orbit around a target, z is up
let yaw = -0.6, pitch = 0.9, dist = META.radius * 1.6, target = [0, 0, 0];
function mul(a, b){ const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }
function perspective(fov, aspect, near, far){ const f = 1 / Math.tan(fov / 2), o = new Float32Array(16);
  o[0] = f / aspect; o[5] = f; o[10] = (far + near) / (near - far); o[11] = -1; o[14] = 2 * far * near / (near - far); return o; }
function basis(){ const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
  const back = [cp * sy, -cp * cy, sp];                    // from target towards the eye
  const right = [cy, sy, 0];
  const up = [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]];
  return {back, right, up}; }
function view(){ const {back, right, up} = basis(); const eye = target.map((t, i) => t + back[i] * dist);
  const dot = v => -(v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2]);
  return new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, dot(right), dot(up), dot(back), 1]); }
function draw(){ const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h); gl.clearColor(0.078, 0.09, 0.11, 1); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const m = mul(perspective(0.8, w / h, dist * 0.01, dist * 20 + META.radius * 4), view());
  const zs = document.getElementById("zscale").value;
  gl.useProgram(mprog);
  gl.uniformMatrix4fv(gl.getUniformLocation(mprog, "m"), false, m); gl.uniform1f(gl.getUniformLocation(mprog, "zs"), zs);
  gl.uniform1f(gl.getUniformLocation(mprog, "photo"), photo);
  const mp = gl.getAttribLocation(mprog, "p"), mc = gl.getAttribLocation(mprog, "c"), mh = gl.getAttribLocation(mprog, "ph");
  for (const key of ["terrain", "buildings", "trees", "osm"]) { const L = layers[key]; if (!L || !L.on) continue;
    gl.bindBuffer(gl.ARRAY_BUFFER, L.pos); gl.enableVertexAttribArray(mp); gl.vertexAttribPointer(mp, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, L.col); gl.enableVertexAttribArray(mc); gl.vertexAttribPointer(mc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, L.photo); gl.enableVertexAttribArray(mh); gl.vertexAttribPointer(mh, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, L.idx); gl.drawElements(gl.TRIANGLES, L.n, gl.UNSIGNED_INT, 0); }
  if (!layers.points.on) return;
  gl.useProgram(prog);
  const pp = gl.getAttribLocation(prog, "p"), pk = gl.getAttribLocation(prog, "k"), ph = gl.getAttribLocation(prog, "ph");
  gl.bindBuffer(gl.ARRAY_BUFFER, pointRgb); gl.enableVertexAttribArray(ph); gl.vertexAttribPointer(ph, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.uniform1f(gl.getUniformLocation(prog, "photo"), photo);
  gl.bindBuffer(gl.ARRAY_BUFFER, pointPos); gl.enableVertexAttribArray(pp); gl.vertexAttribPointer(pp, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, pointCls); gl.enableVertexAttribArray(pk); gl.vertexAttribPointer(pk, 1, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, "m"), false, m);
  gl.uniform1f(gl.getUniformLocation(prog, "size"), document.getElementById("size").value * dpr);
  gl.uniform1f(gl.getUniformLocation(prog, "zs"), zs);
  gl.uniform3fv(gl.getUniformLocation(prog, "pal"), pal); gl.uniform1fv(gl.getUniformLocation(prog, "on"), on);
  gl.drawArrays(gl.POINTS, 0, cls.length); }
let drag = null;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const {right, up} = basis(), s = dist / canvas.clientHeight * 1.1; for (let i = 0; i < 3; i++) target[i] += (-dx * right[i] + dy * up[i]) * s; }
  else { yaw -= dx * 0.005; pitch = Math.min(1.55, Math.max(0.05, pitch + dy * 0.005)); }
  draw(); });
canvas.addEventListener("wheel", e => { e.preventDefault(); dist = Math.min(META.radius * 6, Math.max(20, dist * Math.exp(e.deltaY * 0.001))); draw(); }, {passive: false});
for (const id of ["size", "zscale"]) document.getElementById(id).oninput = draw;
for (const r of document.querySelectorAll("input[name=mode]")) r.onchange = e => { photo = +e.target.value; draw(); };
window.addEventListener("resize", draw); draw();
})();
</script></body></html>
"""
