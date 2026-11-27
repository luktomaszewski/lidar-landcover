# lidar-landcover

Land-cover classification of airborne lidar point clouds on open GUGiK data. The cloud is processed as points, with an own ground filter, a trained classifier and an honest accuracy assessment. The worked example is a stretch of the Widawa valley near Wrocław.

Results of the run on the 2011 data are in `RESULTS.md`.

## Running

Requirements: [uv](https://docs.astral.sh/uv/) (installs the right Python and dependencies), about 10 GB of free disk, 16 GB RAM.

```sh
uv sync                  # environment with pinned versions (uv.lock)
uv run landcover all     # download → process → train → evaluate → products; about 45 min
```

Or step by step (`make <step>` does the same):

| Command | What it does | Output |
|---|---|---|
| `uv run landcover download` | downloads LAZ tiles from the Geoportal | `data/raw/` |
| `uv run landcover process` | ground filter, height above ground, 34 features per point | `data/work/` |
| `uv run landcover train` | trains the classifier on the training area | `data/out/…/model_*.joblib` |
| `uv run landcover evaluate` | classifies both areas, reports agreement with the vendor | `data/out/…/report_*.md` |
| `uv run landcover products` | classified LAZ and GeoTIFF rasters | `data/out/…/laz/`, `*.tif` |
| `uv run landcover sample` | draws points for manual labelling | `data/out/…/sample/` |
| `uv run landcover sample-panels` | renders one image per sample point (top views + cross-sections) for labelling | `sample/panels/*.png` |
| `uv run landcover evaluate-sample` | accuracy against your labels | `sample/sample_report.md` |

`train` and `evaluate` accept `--scheme base|vendor` and `--features lidar|lidar+rgb`, so variants can be compared without editing the config.

## Development

```sh
uv run pre-commit install      # once: lint, type check and tests run before every commit
uv run pre-commit run --all-files
```

## Class schemes

Set in `config.toml` (`scheme = …`). Definitions live in `src/landcover/classes.py`; a new scheme is a few lines.

**`base` (recommended) – 4 learned classes + a height split that is computed, not learned**

| Class | Learned from (vendor codes) | Notes |
|---|---|---|
| `ground_low_cover` | 2 + 3 | The vendor's "low vegetation" is anything up to 40 cm above ground; geometry cannot tell it from ground |
| `vegetation` | 4 + 5 | split into codes 3 / 4 / 5 in the output file by height above ground (0.40 m, 2.00 m) |
| `building` | 6 | |
| `water` | 9 | few points (water absorbs the beam) – the hardest class |

**`vendor` – the 6 vendor classes** (ground, low, medium, high vegetation, building, water). The three vegetation classes are height thresholds, so the classifier is learning a subtraction here.

**What is missing and why**

- *Paved surface / bare ground / grass.* The vendor does not separate them, so there are no labels. Can be added with roads from BDOT10k or a few dozen hand-drawn polygons; intensity and colour should be enough for asphalt. The most worthwhile extension.
- *Species, forest types, crops.* Need spectral data and a time series (Sentinel-2), not lidar alone.
- *Vehicles, power lines, bridges.* No labels in the 2011 data.

**Instead of more vegetation classes: continuous measures.** `products` writes a raster of return density in three layers (0.4–2 m, 2–5 m, above 5 m), corrected for occlusion, plus cover height. For a hydrodynamic model this carries more information than a "medium vegetation" label.

## How it works

```
LAZ (GUGiK) ──► ground filter (ground.py) ──► height above ground
                                                │
              point features (features.py): ◄───┘
              per point · geometry of 16 neighbours · 1 m and 4 m grids · terrain · (RGB)
                                                │
   training area: vendor labels ──► gradient boosting (model.py)
                                                │
   validation area ──► prediction ──► report vs vendor (evaluate.py)
                            │     └─► sample for manual labelling (sample.py) ──► accuracy with intervals
                            └─► LAZ + rasters (products.py)
```

- **Ground** (`ground.py`): a simplified SMRF – morphological opening of a minimum grid with a growing window. It does not use the vendor classification, so the whole chain runs on an unclassified cloud.
- **Features** (`features.py`): height above ground, intensity, returns; shape of the neighbourhood (flat / linear / scattered); in 1 m and 4 m cells: density, cover height, share of multi-return pulses and share of ground points (a tree lets the beam through, a roof does not); intensity range per cell.
- **Classifier** (`model.py`): scikit-learn's `HistGradientBoostingClassifier` – an ensemble of decision trees, i.e. automatically chosen thresholds. Next to it a rule-based classifier with four hand-set thresholds as a baseline.
- **Accuracy** (`accuracy.py`): confusion matrix with rows = reference (stated in code and in every report), confidence intervals from a block bootstrap; for the manual sample the estimators of Olofsson et al. (2014).

## The step the code cannot do for you

The `evaluate` report measures **agreement with the vendor**, not truth. To get real accuracy:

1. `uv run landcover sample` – writes `to_label.csv` and `.geojson` (300 points, 75 per predicted class, shuffled, no hints).
2. `uv run landcover sample-panels` – one image per point with two top views and two cross-sections, drawn from the raw cloud only. For each point fill the `label` column of `to_label.csv` with one of the class names, or leave it empty if you cannot tell. (`to_label.geojson` is there if you prefer to look in QGIS.)
3. Run `uv run landcover evaluate-sample`.

Do not open `key_DO_NOT_OPEN.json` before labelling – it holds the model output and the vendor class of every sample point.

## Other data

Change `series` and `year` in `config.toml`. For this area the Geoportal has: `KRON86` 2011 and `EVRF2007` 2019, 2022, 2024 (12 pts/m²) and 2025 (20 pts/m², different tiling – new tile ids needed). Another area: change `bbox` and the tile lists; ids and file URLs are in `data/raw/…/index.csv` after the first `download`.

A model trained on one flight can be applied to another (a transfer test), but intensity is uncalibrated and differs between sensors – expect a drop, especially for water.

## Data source

Point clouds are open data of the Polish Head Office of Geodesy and Cartography (GUGiK), served through [geoportal.gov.pl](https://www.geoportal.gov.pl/pl/dane/dane-pomiarowe-lidar/) free of charge and for any use. This repository contains no data: `landcover download` fetches the tiles listed in `config.toml` into `data/`, which is git-ignored.

## Limitations

- Training labels are the vendor classification with its errors; the model may reproduce them.
- A tile is processed with a 15 m margin from its neighbours; the outer edge of an area has no margin.
- Intensity is raw (no range or angle correction), and the 2011 scan was flown on five days between 12 July and 6 August.
- Ground filter parameters suit a flat valley; in mountains raise `slope`.
- Point colour comes from photos of unknown exact date, which is why `lidar+rgb` is a separate feature set.
- Prediction is the slow step (about 80 s per 7 M-point tile on an M1).

## License

MIT, see `LICENSE`.
