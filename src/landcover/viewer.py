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

from .config import Config
from .landcover import LEGEND
from .objects import CELL, ROOF_CELL, Grids, build_objects

TERRAIN_STEP = 4            # terrain surface uses every n-th cell of the 1 m grid
TREE_COLOUR, TRUNK_SEGMENTS = (40, 130, 45), 6
ROOF_COLOUR, WALL_COLOUR, TRUNK_COLOUR = (200, 60, 50), (225, 205, 190), (95, 70, 50)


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


def _window(a: np.ndarray) -> np.ndarray:
    """Sum over each 2x2 window: the four cells that touch a grid corner."""
    return a[:-1, :-1] + a[:-1, 1:] + a[1:, :-1] + a[1:, 1:]


def building_mesh(g: Grids, buildings: list[dict], labels: np.ndarray, centre: tuple[float, float, float]) -> Mesh:
    """Roof surfaces from the measured roof heights on a 0.5 m grid, with walls down to the ground.

    Vertices sit on cell corners; a corner's height is the mean of the roof cells that touch it.
    Every roof cell gives two triangles, every cell edge on the outline gives a wall.
    """
    mesh = Mesh()
    k = round(CELL / ROOF_CELL)
    kept = np.zeros(int(labels.max()) + 1, dtype=bool)
    ground_of = np.zeros(len(kept), dtype=np.float32)
    for b in buildings:
        kept[b["label"]] = True
        ground_of[b["label"]] = b["ground"]
    fine_labels = np.repeat(np.repeat(labels, k, axis=0), k, axis=1)
    mask = kept[fine_labels] & (g.roof_fine > 0)
    if not mask.any():
        return mesh
    rows, cols = np.nonzero(mask)
    pad = np.pad(mask, 1)
    height = np.pad(np.where(mask, g.roof_fine, 0.0), 1)                 # roof height above ground, 0 outside
    colour = np.pad(g.roof_fine_rgb.astype(np.float32) * mask[..., None], ((1, 1), (1, 1), (0, 0)))
    touching = np.maximum(_window(pad.astype(np.float32)), 1)             # roof cells around each corner
    corner_h = _window(height) / touching
    corner_rgb = np.stack([_window(colour[..., band]) for band in range(3)], axis=-1) / touching[..., None]
    corner_base = np.zeros(corner_h.shape, dtype=np.float32)              # ground elevation under each corner
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        corner_base[rows + dr, cols + dc] = ground_of[fine_labels[rows, cols]]
    width = corner_h.shape[1]
    used = np.unique(np.concatenate([rows, rows, rows + 1, rows + 1]) * width + np.concatenate([cols, cols + 1, cols, cols + 1]))
    ur, uc = used // width, used % width
    corner_ids = -np.ones(corner_h.shape, dtype=np.int64)
    corner_ids[ur, uc] = np.arange(len(used))

    def position(rr: np.ndarray, cc: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.column_stack([g.x0 + cc * ROOF_CELL - centre[0], g.y1 - rr * ROOF_CELL - centre[1], z - centre[2]])

    a, b_, c, d = corner_ids[rows, cols], corner_ids[rows, cols + 1], corner_ids[rows + 1, cols], corner_ids[rows + 1, cols + 1]
    mesh.add(position(ur, uc, corner_base[ur, uc] + corner_h[ur, uc]), ROOF_COLOUR,
             np.column_stack([a, c, b_, b_, c, d]).ravel(), corner_rgb[ur, uc].astype(np.uint8))
    # walls: one quad per outline edge, from its two roof corners down to the ground
    for dr, dc, (r0, c0), (r1, c1) in ((-1, 0, (0, 0), (0, 1)), (1, 0, (1, 0), (1, 1)), (0, -1, (0, 0), (1, 0)), (0, 1, (0, 1), (1, 1))):
        edge = ~pad[rows + 1 + dr, cols + 1 + dc]                         # the neighbour across this edge is not roof
        if not edge.any():
            continue
        er, ec = rows[edge], cols[edge]
        n = len(er)
        parts, shades = [], []
        for rr, cc in ((er + r0, ec + c0), (er + r1, ec + c1)):
            parts += [position(rr, cc, corner_base[rr, cc] + corner_h[rr, cc]), position(rr, cc, corner_base[rr, cc])]
            shade = np.clip(corner_rgb[rr, cc] * 1.25 + 25, 0, 255).astype(np.uint8)
            shades += [shade, shade]
        j = np.arange(n)                                                  # order: top0, bottom0, top1, bottom1
        mesh.add(np.vstack(parts), WALL_COLOUR, np.column_stack([j, j + n, j + 2 * n, j + 2 * n, j + n, j + 3 * n]).ravel(), np.vstack(shades))
    return mesh


def tree_mesh(trees: list[dict], centre: tuple[float, float, float], limit: int, seed: int) -> Mesh:
    """A trunk and a crown per tree. The crown is widest a third of the way up from its base,
    which is the lowest level where the scan found branches."""
    mesh = Mesh()
    if len(trees) > limit:
        keep = np.random.default_rng(seed).choice(len(trees), limit, replace=False)
        trees = [trees[i] for i in keep]
    n = TRUNK_SEGMENTS
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    i = np.arange(n)
    j = (i + 1) % n
    side = np.column_stack([i, j, i + n, j, j + n, i + n]).ravel()
    crown = np.concatenate([side, np.column_stack([i + n, j + n, np.full(n, 2 * n)]).ravel()])   # two rings and the apex

    def ring(x: float, y: float, radius: float, z: float) -> np.ndarray:
        return np.column_stack([x + radius * unit[:, 0], y + radius * unit[:, 1], np.full(n, z)])

    for t in trees:
        x, y, ground = t["x"] - centre[0], t["y"] - centre[1], t["ground"] - centre[2]
        r, h, base = t["crown_radius"], t["height"], max(t["crown_base"], 0.5)
        shade = 0.75 + 0.25 * min(h / 25.0, 1.0)             # taller trees slightly lighter, to read heights
        mesh.add(np.vstack([ring(x, y, 0.35 * r, ground + base), ring(x, y, r, ground + base + (h - base) / 3), [x, y, ground + h]]),
                 tuple(int(c * shade) for c in TREE_COLOUR), crown, t["rgb"])
        girth = min(0.15 + 0.02 * h, 0.6)
        mesh.add(np.vstack([ring(x, y, girth, ground), ring(x, y, girth, ground + base)]), TRUNK_COLOUR, side, TRUNK_COLOUR)
    return mesh


def build_viewer(cfg: Config, area: str = "validation", max_points: int = 300_000, max_trees: int = 15_000) -> None:
    rng = np.random.default_rng(cfg.seed)
    points, grids, buildings, trees, labels = build_objects(cfg, area)
    c = points.cover
    shares = {code: float((c == code).mean()) for code in LEGEND}          # of all points, before thinning
    weight = np.where(np.isin(c, (1, 2)), 4.0, 1.0)                       # rare classes stay readable
    chosen = rng.choice(len(c), min(max_points, len(c)), replace=False, p=weight / weight.sum())
    centre = (float(points.x.mean()), float(points.y.mean()), float(np.percentile(points.z, 2)))
    pos = np.column_stack([points.x[chosen] - centre[0], points.y[chosen] - centre[1], points.z[chosen] - centre[2]]).astype(np.float32)
    meshes = {"terrain": terrain_mesh(grids, centre), "buildings": building_mesh(grids, buildings, labels, centre),
              "trees": tree_mesh(trees, centre, max_trees, cfg.seed)}
    meta = {
        "title": f"{area} area, {cfg.series} {cfg.year}",
        "count": len(pos),
        "radius": float(np.hypot(pos[:, 0], pos[:, 1]).max()),
        "legend": [{"code": code, "name": name, "colour": list(colour), "share": shares[code]} for code, (name, colour) in LEGEND.items()],
        "layers": [{"key": "terrain", "name": "terrain surface"}, {"key": "buildings", "name": f"building blocks ({len(buildings)})"},
                   {"key": "trees", "name": f"trees ({min(len(trees), max_trees)} of {len(trees)})"}],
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
  <div id="help">drag: rotate &middot; shift-drag or right-drag: pan &middot; wheel: zoom</div></div>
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
const vs = `attribute vec3 p; attribute float k; attribute vec3 ph; uniform mat4 m; uniform float size, zs, photo; uniform vec3 pal[9]; uniform float on[9]; varying vec3 col; varying float vis;
  void main(){ int i = int(k + 0.5); vec3 c = vec3(1.0); float v = 0.0;
    for (int j = 0; j < 9; j++) { if (j == i) { c = pal[j]; v = on[j]; } }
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
  layers[item.key] = {on: true, pos: make(new Float32Array((await bytes(d.pos)).buffer), gl.ARRAY_BUFFER), col: make(await bytes(d.col), gl.ARRAY_BUFFER),
    photo: make(await bytes(d.photo), gl.ARRAY_BUFFER), idx: make(new Uint32Array((await bytes(d.idx)).buffer), gl.ELEMENT_ARRAY_BUFFER), n: d.triangles * 3}; }
const layerBox = document.getElementById("layers");
for (const item of [{key: "points", name: "point cloud"}, ...META.layers]) { if (!layers[item.key]) continue;
  const row = document.createElement("label"); row.className = "row"; row.innerHTML = `<input type="checkbox" checked><span>${item.name}</span>`;
  row.querySelector("input").onchange = e => { layers[item.key].on = e.target.checked; draw(); }; layerBox.appendChild(row); }
const pal = new Float32Array(27).fill(1), on = new Float32Array(9).fill(0);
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
  for (const key of ["terrain", "buildings", "trees"]) { const L = layers[key]; if (!L || !L.on) continue;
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
