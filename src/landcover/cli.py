"""Command line: `uv run landcover <step>`."""
from __future__ import annotations

import argparse

from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="landcover", description="Land-cover classification of airborne lidar point clouds")
    parser.add_argument("--config", default="config.toml")
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("download", help="download LAZ tiles from the Geoportal")
    p = sub.add_parser("process", help="ground, height above ground, point features")
    p.add_argument("--force", action="store_true", help="recompute tiles that are already processed")
    for name, text in (("train", "train the classifier on the training area"), ("evaluate", "predict + report agreement with the vendor")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--scheme")
        p.add_argument("--features")
        if name == "evaluate":
            p.add_argument("--every", type=int, default=1, help="classify only every n-th point (quick comparison)")
    p = sub.add_parser("sample", help="draw points for manual labelling")
    p.add_argument("--per-class", type=int, default=75)
    p.add_argument("--surface", action="store_true", help="sample ground points by surface type instead of classes")
    p = sub.add_parser("sample-panels", help="render an image per sample point for labelling")
    p.add_argument("--ids", type=int, nargs="*", help="only these point ids")
    p.add_argument("--surface", action="store_true", help="panels for the surface-type sample")
    p = sub.add_parser("evaluate-sample", help="accuracy against the manually labelled sample")
    p.add_argument("--features", help="feature set of the model to score (default: from config)")
    p.add_argument("--surface", action="store_true", help="score the surface-type sample")
    p = sub.add_parser("products", help="classified LAZ and GeoTIFF rasters")
    p.add_argument("--no-laz", action="store_true")
    p = sub.add_parser("objects", help="building blocks and single trees as GeoJSON")
    p.add_argument("--area", default="validation")
    p = sub.add_parser("check-buildings", help="compare modelled buildings with BDOT10k and OpenStreetMap footprints (reference only)")
    p.add_argument("--area", default="validation")
    p = sub.add_parser("check-cover", help="compare the land-cover map with BDOT10k classes (reference only)")
    p.add_argument("--area", default="validation")
    p = sub.add_parser("check-forms", help="compare building forms and storeys with BDOT10k (reference only)")
    p.add_argument("--area", default="validation")
    p = sub.add_parser("check-water", help="compare kinds of water with BDOT10k (reference only)")
    p.add_argument("--area", default="validation")
    p = sub.add_parser("viewer", help="standalone 3D viewer of the classified cloud (one HTML file)")
    p.add_argument("--area", default="validation")
    p.add_argument("--points", type=int, default=300_000)
    sub.add_parser("all", help="download -> process -> train -> evaluate -> products")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # imports are local so that `--help` responds instantly
    if args.step in ("download", "all"):
        from .download import download
        from .sentinel import build_composite
        download(cfg)
        build_composite(cfg)
    if args.step in ("process", "all"):
        from .process import process_all
        process_all(cfg, force=getattr(args, "force", False))
    if args.step in ("train", "all"):
        from .model import train
        train(cfg, getattr(args, "scheme", None), getattr(args, "features", None))
    if args.step in ("evaluate", "all"):
        from .evaluate import evaluate
        evaluate(cfg, getattr(args, "scheme", None), getattr(args, "features", None), getattr(args, "every", 1))
    if args.step == "sample":
        if args.surface:
            from .surface_sample import draw_surface_sample
            draw_surface_sample(cfg, args.per_class)
        else:
            from .sample import draw_sample
            draw_sample(cfg, args.per_class)
    if args.step == "sample-panels":
        from .panels import render_panels
        render_panels(cfg, only=args.ids, sample_dir="sample_surface" if args.surface else "sample")
    if args.step == "evaluate-sample":
        if args.surface:
            from .surface_sample import evaluate_surface_sample
            evaluate_surface_sample(cfg)
        else:
            from .sample import evaluate_sample
            evaluate_sample(cfg, feature_set=args.features)
    if args.step == "objects":
        from .objects import build_objects
        build_objects(cfg, args.area)
    if args.step == "check-buildings":
        from .reference import check_buildings
        check_buildings(cfg, args.area)
    if args.step == "check-cover":
        from .reference import check_cover
        check_cover(cfg, args.area)
    if args.step == "check-forms":
        from .reference import check_forms
        check_forms(cfg, args.area)
    if args.step == "check-water":
        from .reference import check_water
        check_water(cfg, args.area)
    if args.step == "viewer":
        from .viewer import build_viewer
        build_viewer(cfg, args.area, args.points)
    if args.step in ("products", "all"):
        from .products import make_products
        make_products(cfg, write_laz=not getattr(args, "no_laz", False))


if __name__ == "__main__":
    main()
