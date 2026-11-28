# lidar-landcover

Land-cover classification of airborne lidar point clouds on open GUGiK data. The cloud is processed as points, with an own ground filter, a trained classifier and an honest accuracy assessment. The worked example is a stretch of the Widawa valley near Wrocław.

Results of the run on the 2011 data are in `RESULTS.md`.

## Findings so far

Points 1-10 come from one site and one flight (two areas about 3 km apart in the Widawa valley, 2011, 92 M points); points 11-12 from the March 2025 flight over the neighbouring part of Wrocław. Numbers are in `RESULTS.md`. Each point says what was measured and how far it can be trusted.

1. **Ground, vegetation and buildings are classified reliably.** On an area the model never saw it agrees with the vendor classification on 97.2% of points and scores 98.0% ± 2.1 on a 300-point check sample labelled independently of both. *Caveat:* the check labels were made by an AI model reading rendered cross-sections, not by a person in the field; a human spot check is still outstanding.
2. **The model is as good as the vendor product, not better.** The vendor classification agrees with the same check labels on 96.3% of points. The model learned from vendor labels, so matching them is the expected ceiling.
3. **Water does not work.** Precision is about 28% ± 13: most points called water are flat, low ground. Water absorbs the beam and leaves few returns, and the model learned from a single lake. Two attempts to fix it failed: features based on data voids (23% → 28%, inside the noise) and a near-infrared orthophoto. *Caveat:* the orthophoto was taken four years after the scan and the training lake changed shape in between, so that test does not settle whether near infrared helps. On the 2025 flight, keeping classifier water only where it is physically plausible (beside a data void, or never green in Sentinel-2) cut wrongly flagged points about eightfold, yet most of what still passed in a spot check was paved or bare ground. Wide water and a narrow river under trees need different cues and no single rule covered both.
4. **A single overall figure hides the difference between methods.** Four hand-set thresholds reach 96.0% agreement against 97.2% for the trained model, yet their building F1 is 0.53 against 0.93. With 63% of points in one class, only per-class figures are informative.
5. **Ground versus low vegetation is a definition problem, not a recognition problem.** With the vendor's six classes, 68% of all disagreement falls between ground and "low vegetation" (anything up to 40 cm), while high vegetation reaches F1 0.99. That is why the default scheme merges the two.
6. **Point colour adds nothing measurable** to the lidar features (+0.1 percentage points, within the confidence interval). *Caveat:* tested once, with earlier settings.
7. **A simple ground filter is enough on flat terrain.** The 120-line filter finds 97.9–99.8% of the vendor's ground points per tile. Not tested on slopes.
8. **Permutation importance can mislead.** It rated the neighbourhood-geometry features near zero, but removing them lowered building F1 from 0.93 to 0.91. Ablation is the check to trust.
9. **Fewer trees cost nothing here.** 100 trees per class at a higher learning rate match 300 trees and predict about three times faster.
10. **Check the timestamps, not the catalogue.** The "2011" scan was flown on five days between 12 July and 6 August, across harvest. The "2025" entry holds two separate flights, one in March and one in August. Season and date spread change what the same field or forest looks like.

11. **Seasonal satellite data helped where colour and a single infrared image did not.** On the March 2025 flight, adding a same-year colour-infrared orthophoto and a Sentinel-2 yearly composite raised agreement with the vendor from 97.6% to 99.3% and building precision from 71% to 93%. *Caveat:* measured against the vendor only, on every fifth point; no independent check sample exists for 2025 yet.
12. **Ground can be split by how green it is over a year, but not into paved versus bare.** A rule on the Sentinel-2 composite separates never-green, seasonally green (arable) and permanently green (grassland) ground. Paved and bare soil return the laser equally and are both never green, and anything narrower than a 10 m pixel is lost. Finding sealed surfaces as "dark in near infrared" failed too: it caught 5 of 47 paved check points. On a 300-point check sample the rule is right 73.7% ± 5.4 of the time: ground under canopy is reliable (91% precision), field versus grassland is right about two times in three, and three quarters of paved or bare ground is missed. *Caveat:* thresholds are conventions (the distributions have no gaps), and more than half of the check labels were marked low-confidence by the AI labellers.

13. **Reference maps show what a check against the vendor cannot.** Compared with BDOT10k and OpenStreetMap (used for comparison only, never as input), the buildings we model cover 94-96% of the mapped building area, but only 57-60% of our building area lies on a mapped footprint: almost nothing is missed and too much is drawn. Switching the objects from the lidar-only model to the one with orthophoto and Sentinel-2 features cut the drawn area by a fifth. Against BDOT10k the map agrees on 92% of building area and 90% of forest, on 73% of arable land, 44% of grassland, 14% of water and 30% of paved road centres. *Caveat:* neither map is ground truth; outlines there follow walls while ours follow roofs with their eaves, and BDOT10k classes describe land use as much as cover.

14. **Plain rules recover what the classifier cannot see, and one thing stays out of reach.** Cells without any return inside the surveyed area are water (mapped water recovered near Wroclaw: 9% -> 47%); ground that is dark in lidar intensity next to green ground of the same flight, and not green in the infrared photo, is asphalt (collector road: 0% -> 74%); where ballast is darker than asphalt the darkest of it is railway (0% -> 92%). Village streets are not found (3%): their surface is as bright as dark soil, and neither intensity, roughness nor shape separated them. *Caveat:* thresholds were set with BDOT10k in view; water under trees is not found.

15. **Rules fitted to one area did not survive the second.** On a city by the sea (Gdansk, another sensor, density and season) the classifier, retrained there, agreed with the vendor as well as before (97.3%, building F1 0.955), but four of the five hand-made rules failed: open water (19% of the sea, because waves return echoes), sealed surfaces (0%), railway (false on roads), masts (37 found, about 6 real). Each was repaired with a cue that holds in both places - Sentinel-2 for large water, intensity relative to green ground, more conditions for masts - and the railway rule became a switch. A first repair fitted to Gdansk alone broke the first area (collector road 72% -> 30%). *Caveat:* two areas are still few; thresholds that fit both are not thereby general. See RESULTS.md.

16. **The trained classifier transfers better than the rules, and unevenly.** Applied unchanged to the other flight, the model trained in the city matched the village model on its own ground (99.2% against 99.3%; buildings 0.933 against 0.915), while the village model lost 2.5 points in the city. A single model trained on both areas was as good as each area's own, and better in Gdansk (98.9% against 97.4%), where the local tiles hold almost no water to learn from. Leaving out uncalibrated intensity and photo bands made transfer worse, not better. *Caveat:* two areas only; agreement is with the vendor's classification.

What these findings do not cover: other terrain beyond these two areas, and accuracy against field truth.

## Running

Requirements: [uv](https://docs.astral.sh/uv/) (installs the right Python and dependencies), about 10 GB of free disk, 16 GB RAM.

```sh
uv sync                  # environment with pinned versions (uv.lock)
uv run landcover all     # download → process → train → evaluate → products
```

`config.toml` is set up for the March 2025 flight (130 M points, about an hour and 25 GB of disk). The 2011 run behind most of `RESULTS.md` is `uv run landcover --config configs/2011.toml all` (about 20 min).

Or step by step (`make <step>` does the same):

| Command | What it does | Output |
|---|---|---|
| `uv run landcover download` | downloads LAZ tiles and, if configured, orthophoto sheets; builds the Sentinel-2 composite | `data/raw/` |
| `uv run landcover process` | ground filter, height above ground, 39 features per point (31 used by the default model) | `data/work/` |
| `uv run landcover train` | trains the classifier on the training area | `data/out/…/model_*.joblib` |
| `uv run landcover evaluate` | classifies both areas, reports agreement with the vendor | `data/out/…/report_*.md` |
| `uv run landcover products` | classified LAZ; the land-cover map (GeoTIFF and a PNG with legend); rasters of classes, cover height, vegetation density and ground surface type | `data/out/…/laz/`, `*.tif`, `*_landcover.png` |
| `uv run landcover objects` | buildings (outline + typical height), roof faces (3D polygons with slope and aspect) and single trees (position, height, crown radius, crown base) | `data/out/…/*_buildings.geojson`, `*_roofs.geojson`, `*_trees.geojson` |
| `uv run landcover check-buildings`, `check-cover` | compare buildings with BDOT10k and OpenStreetMap footprints, and the land-cover map with BDOT10k classes | `data/out/…/*_vs_reference.md`, `*_vs_bdot.md` |
| `uv run landcover viewer` | standalone 3D viewer: point cloud, terrain surface, building blocks and trees in one HTML file, no server; coloured by land cover or by the photo colours stored in the points | `data/out/…/*_viewer.html` |
| `uv run landcover sample` | draws points for manual labelling | `data/out/…/sample/` |
| `uv run landcover sample-panels` | renders one image per sample point (top views + cross-sections) for labelling | `sample/panels/*.png` |
| `uv run landcover sample --surface` (also `sample-panels`, `evaluate-sample`) | the same check-sample workflow for the ground surface types | `sample_surface/` |
| `uv run landcover evaluate-sample` | accuracy against your labels | `sample/sample_report.md` |

`train` and `evaluate` accept `--scheme base|vendor` and `--features lidar|lidar+rgb|lidar+nir|lidar+nir+s2`, so variants can be compared without editing the config.

## Development

```sh
uv run pre-commit install      # once: lint, type check and tests run before every commit
uv run pre-commit run --all-files
```

## How a point gets its class

```
point
 ├─ 1. noise?  more than 1 m below the terrain or 80 m above it ──► dropped
 ├─ 2. ground filter (morphological, no learning) ──► height above ground
 ├─ 3. features: the point, its neighbours, 1 m and 4 m cells, data voids, orthophoto, Sentinel-2
 ├─ 4. classifier (gradient-boosted trees) ──► ground and low cover │ vegetation │ building │ water
 ├─ 5. water check: kept only beside a data void or where never green; otherwise back to ground
 ├─ 6. vegetation split by height: up to 0.4 m │ 0.4-2 m │ above 2 m
 └─ 7. ground split by greenness over the year (Sentinel-2):
        something taller than 2 m above the point ──► under cover
        yearly high NDVI below 0.65 ──► never green
        yearly low NDVI at least 0.30 ──► permanently green (grassland)
        otherwise ──► seasonally green (arable)
```

Only step 4 is learned, from vendor labels. Steps 2, 5, 6 and 7 are explicit rules with thresholds in the code, so the reason for any point's class can be traced. On the map a cell takes the class of its highest point (the view from above): under a tree crown the map shows trees, not ground.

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

## Other flights and areas

Set `series`, `year` and, where one index year holds several flights, `product` in the config. For this part of Wrocław the Geoportal has: `KRON86` 2011; `EVRF2007` 2019 (April), 2022, 2024, and 2025 with two flights (March and August). Tile ids and file URLs are in `data/raw/…/index.csv` after the first `download`. Another area: change `bbox` and the tile lists.

Things that differ between flights and are handled or need care:

- **Coordinates.** Older files are in PL-1992 (EPSG:2180), the 2025 files in PL-2000 (EPSG:2177). Points are converted to PL-1992 on read.
- **Heights.** 2011 is in the Kronsztadt datum, later flights in EVRF2007. Height above ground is unaffected; comparing terrain between flights needs the offset removed.
- **Coverage.** City flights stop at the city boundary; edge tiles can be slivers.
- **Density.** 20 pts/m² in 2011, about 40 in March 2025, about 75 in August 2025. The largest tiles need most of 16 GB.
- **Intensity** is uncalibrated and on a different scale in every flight, so a model trained on one flight should not be expected to transfer unchanged.

## Reference maps are for comparison only

BDOT10k (the national topographic database) and OpenStreetMap are downloaded by `check-buildings` and `check-cover` to compare results against. Nothing from them enters the features, the training labels or the outputs: the classification comes from the lidar cloud and from imagery (orthophoto, Sentinel-2) alone.

## Data source

Point clouds are open data of the Polish Head Office of Geodesy and Cartography (GUGiK), served through [geoportal.gov.pl](https://www.geoportal.gov.pl/pl/dane/dane-pomiarowe-lidar/) free of charge and for any use. Orthophotos come from the same source. The yearly composite is built from Copernicus Sentinel-2 L2A scenes read from the Earth Search catalogue on AWS. This repository contains no data: `landcover download` fetches everything into `data/`, which is git-ignored.

## Limitations

- Training labels are the vendor classification with its errors; the model may reproduce them.
- A tile is processed with a 15 m margin from its neighbours; the outer edge of an area has no margin.
- Intensity is raw (no range or angle correction), and the 2011 scan was flown on five days between 12 July and 6 August.
- Ground filter parameters suit a flat valley; in mountains raise `slope`.
- Buildings are modelled as flat roof faces fitted to the top surface of each building (RANSAC planes, outlines squared to the building axis, face borders on the lines where planes meet) with walls to the ground. Plain gabled, hipped and flat roofs come out well; dormers, towers and roofs partly under trees are rough. Two tests decide which candidates are modelled: the laser must not reach the ground under the object (more than 20% of returns from the ground means a clump of trees), and the top must lie on planes (60% of it). A solid object without planes - a roofless ruin - is modelled as flat levels instead. On the validation area this rejected 28 of 287 candidates, none of them on a mapped footprint; the two thresholds were chosen on that same area with the maps in view, so the figure is optimistic. Building points left outside every building (parked vehicles, yard clutter - about 14% of them) are moved to "other" in the viewer, not yet in the raster map. Outlines follow the roof edge and a 1 m grid, so they are larger than footprints on maps. Trees are tops of the canopy height model; each crown is the canopy that climbs to that top, and its shape is the radius of its returns measured at six heights in eight directions. Counts in closed forest are approximate, and in a leaf-off scan crowns are bare branches. There is no class for power lines: wires and poles are classified as vegetation. Objects with no returns below 70% of their height are dropped as wires (88 on the validation area), which removed a third of the "trees" standing on power lines mapped in OpenStreetMap; wires over vegetation still become trees. A tall object far too slender for a tree is drawn as a mast. Poles are not found, and a model with an extra class for the vendor's "unclassified" points did not learn them (RESULTS.md).
- Buildings carry a storey estimate, a roof form and a form (tower block, block, house, hall, ...) derived from height and footprint: shape, not use. Only a quarter to a third of mapped buildings correspond to exactly one object of ours; neighbours built wall to wall are merged.
- Water is one class in the map; a separate raster (`*_water_kinds_1m.tif`) sorts its patches into sea or large lake, river or canal, and pond, by size and shape only. Water under tree crowns and narrow streams are not found; finding channels in the terrain model was tried and gave mostly unconfirmed strips.
- The ground surface types are a rule with conventional thresholds, about 74% accurate on a check sample. Sealed surfaces, railway ballast and open water are separate rules on a 0.5 m grid (`overlay.py`); they find dark asphalt and open water only, need the colour-infrared photo, and leave slivers of false water at the edge of the surveyed area.
- Point colour comes from photos of unknown exact date, which is why `lidar+rgb` is a separate feature set.

## License

MIT, see `LICENSE`.
