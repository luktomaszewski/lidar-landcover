# lidar-landcover

Land-cover classification of airborne lidar point clouds on open GUGiK data. The cloud is processed as points, with an own ground filter, a trained classifier and an honest accuracy assessment. The worked example is a stretch of the Widawa valley near Wrocław.

Results of the run on the 2011 data are in `RESULTS.md`.

## Findings so far

From one site (two areas about 3 km apart in the Widawa valley, 2011 flight, 92 M points). Numbers are in `RESULTS.md`. Each point says what was measured and how far it can be trusted.

1. **Ground, vegetation and buildings are classified reliably.** On an area the model never saw it agrees with the vendor classification on 97.2% of points and scores 98.0% ± 2.1 on a 300-point check sample labelled independently of both. *Caveat:* the check labels were made by an AI model reading rendered cross-sections, not by a person in the field; a human spot check is still outstanding.
2. **The model is as good as the vendor product, not better.** The vendor classification agrees with the same check labels on 96.3% of points. The model learned from vendor labels, so matching them is the expected ceiling.
3. **Water does not work.** Precision is about 28% ± 13: most points called water are flat, low ground. Water absorbs the beam and leaves few returns, and the model learned from a single lake. Two attempts to fix it failed: features based on data voids (23% → 28%, inside the noise) and a near-infrared orthophoto. *Caveat:* the orthophoto was taken four years after the scan and the training lake changed shape in between, so that test does not settle whether near infrared helps.
4. **A single overall figure hides the difference between methods.** Four hand-set thresholds reach 96.0% agreement against 97.2% for the trained model, yet their building F1 is 0.53 against 0.93. With 63% of points in one class, only per-class figures are informative.
5. **Ground versus low vegetation is a definition problem, not a recognition problem.** With the vendor's six classes, 68% of all disagreement falls between ground and "low vegetation" (anything up to 40 cm), while high vegetation reaches F1 0.99. That is why the default scheme merges the two.
6. **Point colour adds nothing measurable** to the lidar features (+0.1 percentage points, within the confidence interval). *Caveat:* tested once, with earlier settings.
7. **A simple ground filter is enough on flat terrain.** The 120-line filter finds 97.9–99.8% of the vendor's ground points per tile. Not tested on slopes.
8. **Permutation importance can mislead.** It rated the neighbourhood-geometry features near zero, but removing them lowered building F1 from 0.93 to 0.91. Ablation is the check to trust.
9. **Fewer trees cost nothing here.** 100 trees per class at a higher learning rate match 300 trees and predict about three times faster.
10. **Check the timestamps, not the catalogue.** The "2011" scan was flown on five days between 12 July and 6 August, across harvest. The "2025" entry holds two separate flights, one in March and one in August. Season and date spread change what the same field or forest looks like.

What these findings do not cover: other terrain, other sensors, transfer between flights, and accuracy against field truth.

## Running

Requirements: [uv](https://docs.astral.sh/uv/) (installs the right Python and dependencies), about 10 GB of free disk, 16 GB RAM.

```sh
uv sync                  # environment with pinned versions (uv.lock)
uv run landcover all     # download → process → train → evaluate → products; about 20 min
```

Or step by step (`make <step>` does the same):

| Command | What it does | Output |
|---|---|---|
| `uv run landcover download` | downloads LAZ tiles from the Geoportal | `data/raw/` |
| `uv run landcover process` | ground filter, height above ground, 39 features per point (31 used by the default model) | `data/work/` |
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
- **Features** (`features.py`): height above ground, intensity, returns; distance to data voids; shape of the neighbourhood (flat / linear / scattered); in 1 m and 4 m cells: density, cover height, share of multi-return pulses and share of ground points (a tree lets the beam through, a roof does not); intensity range per cell.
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

## License

MIT, see `LICENSE`.
