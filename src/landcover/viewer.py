"""Standalone 3D viewer: one HTML file with a thinned, classified point cloud embedded in it.

No server and no external libraries: open the file in a browser. Drag to rotate, shift-drag or
right-drag to pan, wheel to zoom; the legend switches classes on and off.
"""
from __future__ import annotations

import base64
import json

import numpy as np

from .classes import SCHEMES
from .config import Config
from .evaluate import pred_dir
from .landcover import LEGEND, landcover_codes
from .process import load_tile
from .products import final_codes


def build_viewer(cfg: Config, area: str = "validation", max_points: int = 500_000) -> None:
    rng = np.random.default_rng(cfg.seed)
    preds = pred_dir(cfg, SCHEMES[cfg.scheme].name, cfg.feature_set)
    xs, ys, zs, cs = [], [], [], []
    tiles = cfg.tiles(area)
    for tile in tiles:
        t = load_tile(cfg, tile)
        code, surface = final_codes(cfg, t, np.load(preds / f"{tile}.npy"))
        cover = landcover_codes(code, surface)
        keep = np.flatnonzero(cover > 0)
        xs.append(t["x"][keep])
        ys.append(t["y"][keep])
        zs.append(t["z"][keep])
        cs.append(cover[keep])
    x, y, z, c = (np.concatenate(a) for a in (xs, ys, zs, cs))
    shares = {code: float((c == code).mean()) for code in LEGEND}          # of all points, before thinning
    # thin: buildings and water are rare, keep relatively more of them so they stay readable
    weight = np.where(np.isin(c, (1, 2)), 4.0, 1.0)
    chosen = rng.choice(len(x), min(max_points, len(x)), replace=False, p=weight / weight.sum())
    x, y, z, c = x[chosen], y[chosen], z[chosen], c[chosen]
    centre = (float(x.mean()), float(y.mean()), float(np.percentile(z, 2)))
    pos = np.column_stack([x - centre[0], y - centre[1], z - centre[2]]).astype(np.float32)
    meta = {
        "title": f"{area} area, {cfg.series} {cfg.year}",
        "count": len(pos),
        "radius": float(np.hypot(pos[:, 0], pos[:, 1]).max()),
        "legend": [{"code": code, "name": name, "colour": list(colour), "share": shares[code]}
                   for code, (name, colour) in LEGEND.items()],
    }
    html = (TEMPLATE.replace("__META__", json.dumps(meta))
            .replace("__POS__", base64.b64encode(pos.tobytes()).decode())
            .replace("__CLS__", base64.b64encode(c.astype(np.uint8).tobytes()).decode()))
    path = cfg.out_dir / f"{area}_viewer.html"
    path.write_text(html)
    print(f"{len(pos):,} points -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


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
</style></head><body>
<canvas id="c"></canvas>
<div id="panel"><h1 id="title"></h1><div id="legend"></div>
  <div class="ctl"><span>point size</span><input id="size" type="range" min="1" max="6" step="0.5" value="2"></div>
  <div class="ctl"><span>height &times;</span><input id="zscale" type="range" min="1" max="5" step="0.5" value="1"></div>
  <div id="help">drag: rotate &middot; shift-drag or right-drag: pan &middot; wheel: zoom</div></div>
<script>
const META = __META__;
const bytes = s => Uint8Array.from(atob(s), ch => ch.charCodeAt(0));
const pos = new Float32Array(bytes("__POS__").buffer);
const cls = bytes("__CLS__");
const canvas = document.getElementById("c");
const gl = canvas.getContext("webgl", {antialias: true});
const vs = `attribute vec3 p; attribute float k; uniform mat4 m; uniform float size, zs; uniform vec3 pal[9]; uniform float on[9]; varying vec3 col; varying float vis;
  void main(){ int i = int(k + 0.5); vec3 c = vec3(1.0); float v = 0.0;
    for (int j = 0; j < 9; j++) { if (j == i) { c = pal[j]; v = on[j]; } }
    col = c; vis = v; gl_Position = m * vec4(p.x, p.y, p.z * zs, 1.0); gl_PointSize = v > 0.5 ? size : 0.0; }`;
const fs = `precision mediump float; varying vec3 col; varying float vis; void main(){ if (vis < 0.5) discard; gl_FragColor = vec4(col, 1.0); }`;
function shader(type, src){ const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const prog = gl.createProgram(); gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);
function buffer(data, name, n){ const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0); }
buffer(pos, "p", 3); buffer(Float32Array.from(cls), "k", 1);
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
  gl.uniformMatrix4fv(gl.getUniformLocation(prog, "m"), false, m);
  gl.uniform1f(gl.getUniformLocation(prog, "size"), document.getElementById("size").value * dpr);
  gl.uniform1f(gl.getUniformLocation(prog, "zs"), document.getElementById("zscale").value);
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
window.addEventListener("resize", draw); draw();
</script></body></html>
"""
