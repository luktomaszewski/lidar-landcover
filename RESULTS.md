# Results

Two runs: the 2011 flight (most of this file; `configs/2011.toml`) and the March 2025 flight (last section; `config.toml`).

## 2011 flight (KRON86)

Data: 13 tiles of job M-3334-010/11, LAS 1.2 point format 3, 92 M points, 18–25 pts/m². GPS timestamps put the flights on 12 and 14 July and 3–6 August 2011. Training area: 4 tiles (Paniowice), validation area: 9 tiles (Świniary).

All figures below are **agreement with the vendor classification** on the validation area, not accuracy against ground truth. Full reports: `data/out/KRON86_2011/report_*.md`.

## Ground filter

Own filter vs vendor class 2, per tile: recall 97.9–99.8%, precision 70–87%. Of the points we call ground, 94–99.9% are vendor ground or vendor "low vegetation" – i.e. the difference is where the 0–40 cm band is cut, not where the terrain is.

## Variants

| Variant | Agreement (95% CI) | ground/low | vegetation | building | water |
|---|---|---|---|---|---|
| `base`, lidar features (all points, current settings) | 97.2% (96.7–97.6) | 0.979 | 0.967 | 0.931 | 0.198 |
| `base`, lidar + RGB (every 10th point) | 97.3% (96.8–97.7) | 0.980 | 0.969 | 0.947 | 0.245 |
| hand-set rules, 4 thresholds | 96.0% (95.2–96.6) | 0.980 | 0.946 | 0.525 | 0.001 |
| everything = most frequent class | 62.7% | | | | |

Per-class values are F1. The RGB and `vendor` rows were measured with the earlier settings (300 trees, no void features); the first row then read 0.935 for buildings and 0.223 for water.

`vendor` scheme, 6 classes (every 10th point): **91.4%** (90.7–92.1). F1: ground 0.926, low veg 0.806, medium veg 0.906, high veg 0.993, building 0.943, water 0.212.

## What the numbers say

1. **Buildings, vegetation and ground are reproduced well** on an area the model never saw (F1 0.94–0.98), and the gap to the training area is small (98.3% vs 97.2%).
2. **Water does not transfer**: F1 0.91 on the training area, 0.22 on validation. Training water is an open gravel-pit lake, validation water is a narrow river under trees and makes up 0.3% of points. Lidar alone is the wrong tool here; water should come from data voids or from a map layer (BDOT10k).
3. **Overall agreement hides the difference between methods.** Hand-set rules reach 96.0% vs 97.2% for the trained model, yet their building F1 is 0.53 vs 0.94. With 63% of points in one class, per-class figures are the ones to read.
4. **RGB adds almost nothing**: +0.1 pp overall, building F1 0.935 → 0.947, inside or at the edge of the confidence intervals. On these data, adding colour to the lidar features does not improve the result.
5. **Six classes: 91.4%.** 68% of all disagreement is ground ↔ low vegetation (5.8 of 8.6 pp), while high vegetation is at 0.993. The hard part is the 0–40 cm band, and it is a definition problem rather than a recognition problem.
6. **Feature importance**: height above ground dominates, then height above the local terrain minimum, the share of multi-return pulses in a 4 m cell, distance to the nearest data void and mean intensity. Permutation importance rates the neighbourhood-geometry features near zero, but an ablation says otherwise: without them building F1 drops from 0.93 to 0.91. They stay.

## Speed

Measured on an M1 with 16 GB, per 7 M-point tile.

| Step | Before | Now | Change |
|---|---|---|---|
| prediction | 89 s | 27 s | 100 trees per class at learning rate 0.2 instead of 300 at 0.1 – same accuracy |
| ground + features | 35–44 s | 19–39 s | neighbourhood geometry only for points more than 0.3 m above ground |
| training | 86 s | 30 s | fewer trees |

## Accuracy against an independent check sample

300 points drawn at random from the validation area, 75 per predicted class, labelled blind from rendered cross-sections (`landcover sample-panels`) – without the model output or the vendor class. Labelling was done by an AI model (Claude Opus) reading the images, not by a person and not in the field; 56 labels were marked low-confidence and 1 point could not be assigned. Estimators: Olofsson et al. (2014).

Overall accuracy: **98.0% ± 2.1** (95%, n = 299).

| class | precision | recall | estimated share of points |
|---|---|---|---|
| ground_low_cover | 98.7 ± 2.6 | 98.1 ± 2.0 | 62.6% |
| vegetation | 97.3 ± 3.7 | 97.6 ± 4.5 | 35.4% |
| building | 95.9 ± 4.6 | 98.6 ± 2.8 | 1.9% |
| water | 28.0 ± 12.5 | 82.4 ± 18.2 | 0.1% |

- The figure matches the agreement with the vendor (97.2%), so that agreement was not hiding a large error.
- **Water is over-predicted three- to fourfold**: most points the model calls water are plain ground (fields, tracks, yards, ground under crops). Two features built on data voids (share of empty cells around a point, distance to the nearest void) did not fix it: precision moved from 23% to 28%, inside the noise. Cause not established; the training water is a single gravel-pit lake and the vendor's own water labels disagree with the check labels on a quarter of the points.
- The vendor classification agrees with the same labels on 96.3% of points (plain share of the sample), i.e. it is not measurably better than the model.
- On the 244 high-confidence labels alone accuracy is 99.7%; that is an upper bound, because it drops exactly the hard cases.

## Near-infrared orthophoto (2015) as extra features

Feature set `lidar+nir` adds near-infrared brightness, NDVI and NDWI from a colour-infrared orthophoto. The closest available year is 2015, four years after the scan.

| | lidar | lidar + NIR (2015) |
|---|---|---|
| check sample, overall | 98.0% ± 2.1 | 98.5% ± 1.9 |
| building precision | 95.9 ± 4.6 | 97.3 ± 3.8 |
| vegetation precision | 97.3 ± 3.7 | 98.7 ± 2.6 |
| water precision | 28.0 ± 12.5 | 1.5 ± 2.9 |
| water F1 vs vendor | 0.198 | 0.107 |

No measurable gain for the main classes; water got worse. The likely reason, not verified: the training water is a gravel pit whose shoreline moved between 2011 and 2015, so vendor water labels from 2011 fall partly on land in the 2015 image. The test is confounded by the time gap and does not show whether near infrared helps when both data sets are from the same year.

## Not yet known

- Whether a human labeller agrees with the AI labels; a spot check of 30-40 points would tell.
- How the model transfers to the 2019, 2022, 2024 and 2025 flights of the same area.
- Why water fails, and whether a near-infrared orthophoto fixes it.

## March 2025 flight (EVRF2007, product 84048)

12 tiles, 141 M points, flown on 19 March 2025 (leaf-off), 20-45 pts/m². Training area: Odra river, floodplain forest and the sewage treatment plant (6 tiles). Validation area: Świniary (6 tiles, about 4 km east). All figures are agreement with the vendor classification on the validation area; there is no independent check sample for this flight yet.

| | lidar | lidar + NIR orthophoto + Sentinel-2 (every 5th point) |
|---|---|---|
| overall agreement | 97.6% (97.0–98.0) | 99.3% (99.1–99.4) |
| ground_low_cover F1 | 0.981 | 0.995 |
| vegetation F1 | 0.995 | 0.997 |
| building F1 | 0.816 | 0.915 |
| building precision | 71.2% | 92.5% |
| vendor ground called water | 1.61% of points | 0.34% |

- Own ground filter vs vendor ground: recall 98–100% on all 12 tiles.
- With lidar features alone the model over-predicts buildings (one in four building points is not a vendor building). Training buildings are mostly a treatment plant, validation buildings are houses; whether that is the cause was not tested.
- The vendor marks almost no water in the validation area, so water cannot be scored. The lidar-only model calls patches of fields water; who is right is unknown.
- Hand-set rules reach 98.8% overall but find only 41% of buildings.
- The orthophoto (2025, 0.25 m, colour-infrared) is leaf-on while the scan is leaf-off; the Sentinel-2 composite uses 51 scenes of 2025.

### Ground surface types (rule on the Sentinel-2 composite)

| type | rule | share of ground points, validation |
|---|---|---|
| never green | yearly high NDVI < 0.65 | 3.1% |
| seasonally green | high ≥ 0.65, yearly low < 0.30 | 33.8% |
| permanently green | yearly low ≥ 0.30 | 29.5% |
| under canopy or roof | something taller than 2 m in the same 1 m cell | 33.6% |

Unsupervised clustering of ground points on spectral, seasonal and intensity features did not separate paved surfaces from bare soil: median laser intensity is the same for both.

**Check sample.** 300 ground points of the validation area, 75 per assigned type, labelled blind by an AI model (Claude Opus) from rendered panels with a summer colour-infrared orthophoto crop. The labellers marked 158 of the 300 labels as low-confidence, mostly field-or-meadow, crown-edge and paved-or-gravel calls; one summer image cannot show whether a parcel is ploughed during the year.

Overall accuracy: **73.7% ± 5.4** (95%).

| type | precision | recall | estimated share of ground |
|---|---|---|---|
| never green | 57.3 ± 11.3 | 23.2 ± 9.7 | 7.6% |
| seasonally green | 66.7 ± 10.7 | 80.0 ± 7.7 | 28.2% |
| permanently green | 64.0 ± 10.9 | 64.1 ± 8.9 | 29.4% |
| under canopy or roof | 90.7 ± 6.6 | 87.7 ± 6.4 | 34.8% |

- **Under canopy** is reliable; it comes from the lidar, not from the satellite.
- **Never green misses about three quarters of paved and bare ground.** What it flags is mostly right (43 of 75 sampled points are paved or bare), but roads and yards narrower than a 10 m pixel end up in the green types.
- **Field versus grassland is right about two times in three**, and that is also where the labels themselves are least certain.
- On the 142 high-confidence labels accuracy is 88.5% ± 5.6; an upper bound, since it drops the hard cases.

### Water (March 2025)

The classifier alone calls 1.6% of the validation points water, almost all of them wrongly (flat, low ground). Three things were tried on top of it; figures are against the vendor's water class, which is itself sparse (0.02% of validation points) and of unknown quality.

| approach | vendor water found, training area (Odra, basins) | vendor water found, validation (Widawa) | non-water points called water, validation |
|---|---|---|---|
| classifier alone | 99.4% (trained there) | 70.0% | 1.61% |
| rule: dark in near infrared, never green, weak return | 53.5% | 0.0% | 0.17% |
| rule: weak return beside a data void, low in the terrain | 4.2% | 54.2% | 0.04% |
| classifier, kept only beside a data void | 9.2% | 65.2% | 0.07% |
| **classifier, kept beside a void or where never green (in use)** | 94.0% | 65.2% | 0.21% |

- There are two kinds of water and no single cue covers both. A wide river and basins return the laser everywhere and are visible in imagery; a narrow river under trees is invisible in imagery (the summer crowns cover it) and shows in the leaf-off scan only as weak returns next to cells with no returns.
- The check in use cuts wrongly flagged points about eightfold and keeps the wide water, but what still passes in the validation area is mostly not water: of six such points looked at, one was a river bank at the waterline and five were paved yards, an asphalt road and bare ground. "Never green" lets exactly those through.
- The stricter void-only check would remove most of them at the cost of nine tenths of the wide water. Water is therefore still not solved; a check sample for water has not been made.

### Sealed surfaces (not solved)

The colour-infrared orthophoto showed asphalt roads as dark, non-vegetated strips, so "dark in near infrared and not water" was tried as a paved class. Against the surface check sample it found 5 of 47 points labelled paved: concrete, paving stones and gravel are bright. Dropped.

### Point colour as features (March 2025)

The colours stored in the points come from photos of the same early-spring date as the scan, unlike the summer orthophoto. Agreement with the vendor, validation area, every 5th point:

| features | overall | building F1 |
|---|---|---|
| lidar | 97.6% | 0.816 |
| lidar + point colour | 97.4% | 0.837 |
| lidar + point colour + Sentinel-2 | 99.3% | 0.869 |
| lidar + NIR orthophoto + Sentinel-2 | 99.3% | 0.915 |

Colour of the right date still adds nothing on its own. The gain comes from Sentinel-2, and near infrared helps buildings more than colour does.

### Objects (March 2025, validation area)

From the cloud classified with lidar + orthophoto + Sentinel-2 features: 287 building candidates, of which **259 buildings** pass the see-through and roof tests (median height 5.0 m, 6.4 ha), with **1384 roof faces** (873 pitched more than 10 degrees), and **4821 trees** of 4 m or more.

Buildings against reference maps (comparison only; "found" and "confirmed" = at least half the footprint covered):

| reference | footprints | found by us | our objects confirmed | reference area covered | our area on a footprint |
|---|---|---|---|---|---|
| BDOT10k | 312 (3.85 ha) | 300 (96%) | 167 of 259 (64%) | 96% | 58% |
| OpenStreetMap | 480 (4.19 ha) | 427 (89%) | 206 of 259 (80%) | 94% | 61% |

- With the lidar-only model the same comparison gave 305 objects on 8.28 ha, 45-48% of it on a footprint: the better classifier removed a fifth of the drawn area without losing buildings.
- We still draw about 1.6 times the mapped building area. Part of that is definition (roof edge with eaves on a 1 m grid versus wall outline), part is real excess; the split was not measured.
- The roof test alone (60% of the top on planes) rejected 13 candidates, 2 of them real; one is a palace ruin without a roof. Adding the see-through test (share of returns from the ground under the object: real buildings 1-10%, tree clumps typically above 13%) and modelling solid objects without planes as flat levels gives 28 rejected, none on a mapped footprint, and the ruin back as a 10-level block. Both thresholds were chosen on this area with the maps in view; they have not been checked on another area.
- 14% of points classified as building lie outside every candidate. They are low (top under 2.5 m; 1-34% on a mapped footprint depending on height): parked vehicles and yard clutter. The object step moves them to "other".
- Trees against OpenStreetMap power lines (8 lines, 32 poles; the map is incomplete): 97 tree objects stood within 2 m of a line. Dropping objects with no returns below 70% of their height removes 88 objects, 33 of them on a mapped line and 55 elsewhere (1% of the trees away from mapped lines; not inspected). 64 remain on lines: wires above vegetation, or real trees.

### Power lines, poles and masts (March 2025, validation area)

The vendor classification has no class for them. Of the returns above 3 m on poles mapped in OpenStreetMap the vendor leaves 66% unclassified (code 1) and calls the rest high vegetation; on lines 32%; a 33 m lattice mast is 60% "high vegetation".

- **A model with an extra class trained on the vendor's code 1 (`--scheme base+other`) was tried and not adopted.** The class reaches F1 0.36 on the validation area (0.87 on the training area), finds 74% of the unclassified returns on mapped lines but 14% of those on mapped poles and none on the mast, and building F1 falls from 0.92 to 0.87.
- **Wires**: tree objects with no returns below 70% of their height are dropped (see Objects above); wires above vegetation stay.
- **Masts**: a tree object at least 15 m tall whose crown radius is under 6% of its height, with returns in at least 60% of the 2 m height steps near its axis, at most 3 cells reaching half its height in the ring 4-6 m around it, and no modelled building at least half as tall within 3 m. One object qualifies here, the real mast (ratio 0.04; trees 0.15-0.46). The last three conditions come from the second area (see Gdansk below).
- **Poles are not found.** A pole with its wires is not slender (ratio 0.11-0.40, inside the range of trees), and is one cell wide, so it is no longer a tree either: it is simply absent from the objects.

### Land-cover map against BDOT10k (March 2025, validation area)

Each row: where BDOT10k has the class, what our map shows (share of the row's area). Comparison only.

| BDOT10k class | area | our map |
|---|---|---|
| building | 3.96 ha | building 92% |
| forest | 44.6 ha | trees 90%, grassland 8% |
| arable land | 75.7 ha | arable 73%, grassland 17%, trees 4% |
| grassland | 61.1 ha | grassland 44%, trees 30%, arable 14%, shrubs 9% |
| water | 3.48 ha | water 47%, trees 30%, arable 9%, grassland 7%, shrubs 7% |
| watercourse line, 1 m each side | 0.82 ha | water 38%, trees 50% |
| paved road, centre strip: collector roads | 0.84 ha | sealed 74%, never-green 7%, water 6%, building 6%, arable 5% |
| paved road, centre strip: local and internal | 0.55 ha | sealed 3%, grassland 46%, trees 25%, arable 12%, never-green 11% |
| railway track, 1.5 m each side | 0.23 ha | railway ballast 92%, building 6% |

Areas now include cells without any return inside the surveyed area (the earlier table left them out, which hid most of the water: 30% of mapped water had no returns).

Three rules on a 0.5 m grid were added after the first comparison (`overlay.py`); before them the same rows read water 9%, watercourse 2%, collector roads 0% sealed and 16% building, railway 90% arable:

- **Open water = cells without returns.** 1.7 ha of such cells, 88% of it within 3 m of mapped water. Growing water outwards from them at the water level was tried and dropped: recall rose to 54-60% while the share near mapped water fell to 45-51%.
- **Sealed = dark in lidar intensity (under half the area's median ground intensity) and not green in the colour-infrared photo.** Finds the collector road (asphalt, 7 m). It does not find village streets: their surface returns 55-75% of the median, the same as dark soil. Thresholds up to 0.9 with a shape filter (strips under 8-12 m wide, over 30-60 m long) reached 12-48% of local streets while 16-31% of the detected area fell on arable fields, so they were not adopted.
- **Railway ballast = the darkest sealed cells** (under 38% of the median). 98% of sealed cells on the mapped track and 0% on mapped roads fall on the right side - on one railway line; nothing says the threshold holds elsewhere.
- Building cells in groups under 25 m2 or under 2.5 m high (vehicles) become "other"; on the collector road that took "building" from 16% to 6%.
- A patch of "ballast" must be at least 100 m long; shorter very dark patches (puddles, wet soil, heaps) were drawn as railway before that and are now plain "sealed", which is not always true either.
- Surface roughness (height spread of ground returns in a 0.5 m cell) is the same on asphalt and on fields (5 mm median) and separates nothing.

- Buildings and forest agree well with an independent source.
- A third of the mapped water lies under tree crowns, and the map shows the top of what is there; narrow streams in forest are not found.
- BDOT10k "grassland" includes meadows with trees and gardens, so the 30% trees in that row is not all error.
- All thresholds of the three rules were set on this area with BDOT10k in view; they are unchecked elsewhere.

The table above is the state after the rules were revised on a second area (next section); thresholds are now relative to green ground of the same flight (sealed: under 50% of its median intensity, ballast: under 38%) and "not green" is NDVI below 0 in the colour-infrared photo.

## Second area: Gdansk, October 2024 flight

Zaspa, Przymorze and the beach at Brzezno: tall housing blocks, a park, sand, open sea. 19 sheets (5.6 km2) for results, 8 neighbouring sheets for training; the model was trained again here. The index calls the flight "12 pts/m2"; the files hold about 75 pts/m2, and every third point was used. Config: `configs/gdansk-2024.toml`.

Agreement of the point classification with the vendor on the result area (70 M points): 97.3% overall; F1 ground 0.97, vegetation 0.99, building 0.955, water 0.04 (the training sheets hold 351 water points).

**What did not transfer from the first area, and what was changed:**

| rule as built on the first area | in Gdansk | change | first area afterwards |
|---|---|---|---|
| water = cells without returns | 19% of mapped water (waves return echoes) | plus: yearly median MNDWI of Sentinel-2 above 0.2 | unchanged, 47% (waters there are narrower than a 10 m pixel) |
| sealed = under 50% of the median ground intensity, NDVI under -0.2 | 0% of roads (the median ground of a city is itself paved; the photo series has another NDVI scale: asphalt -0.06 against -0.31) | reference = green ground; NDVI under 0 | 74% of collector roads (72% before) |
| ballast = darkest sealed cells | none on tracks, 13% of collector roads called railway (ballast is as dark as asphalt here) | the rule is a config switch, off by default | 92% with the switch on |
| mast = tall and slender | 37 objects: about 15 spans of high-voltage wires, about 11 walls of tower blocks, about 6 real poles, 3 trees (judged from side views) | three more conditions (Objects section) | the one real mast still found |
| 0.5 m grid at 25 pts/m2 or more | scan lines lie further apart than 0.5 m: a third of the cells empty | 1 m grid where over 5% of 0.5 m cells are empty | unchanged (0.5 m) |

A first attempt at a threshold relative to green ground (42%, fitted to Gdansk) cut the collector road of the first area from 72% to 30% and lost its railway and its mast: asphalt returns 46% of the intensity of green ground there and 37% in Gdansk. The ratio is not a constant of the material; 50% happens to cover both flights.

**Land-cover map against BDOT10k after the changes (share of the row's area):**

| BDOT10k class | area | our map |
|---|---|---|
| water (mostly sea) | 75.4 ha | water 95%, sealed 3% |
| forest | 74.4 ha | trees 94% |
| building | 37.0 ha | building 93% |
| grassland | 206.7 ha | grassland 36%, trees 43%, never-green 12%, sealed 3% |
| paved road, centre strip: collector roads | 7.2 ha | sealed 71%, never-green 10%, building 5% |
| paved road, centre strip: local and internal | 11.9 ha | sealed 51%, never-green 24%, trees 14% |
| railway track, 1.5 m each side | 1.4 ha | sealed 41%, never-green 17% |

- BDOT10k "grassland" is mostly estate greenery with trees here.
- **Sand** (new class): never vegetated in Sentinel-2 (yearly high NDVI under 0.3), not green in the photo, at least 75% as bright as green ground, in patches of 100 m2 or more; dark ground within 15 m of both sand and water is wet sand. 13.7 ha, about 12 ha of it the beach; the other 1.7 ha was not inspected. A narrow strip of wet sand at the waterline is still drawn as never-green or sealed. Fitted to one beach.

**Objects:** 851 building candidates, 710 buildings (48.5 ha, 5566 roof faces), 16 302 trees, 3 masts.

| reference | footprints | found by us | our objects confirmed | reference area covered | our area on a footprint |
|---|---|---|---|---|---|
| BDOT10k | 952 (43.5 ha) | 779 (82%) | 458 of 710 (65%) | 77% | 69% |
| OpenStreetMap | 1358 (42.1 ha) | 1096 (81%) | 495 of 710 (70%) | 77% | 67% |

- The see-through and roof tests rejected 141 candidates, 7-8 of them on a mapped footprint. On the first area, where the thresholds were set, none was lost.
- Masts: the 3 that remain are among the about 6 judged real in the side views; thin poles return too few echoes for the continuity condition. High-voltage wires are removed from the trees but are not objects.
- Not checked by eye: the 3D viewer after the last rebuild, the sand outside the beach, the building objects.

## Kinds of water (both areas)

Every patch of water in the map gets a kind from its size and shape (`water.py`): at least 5 ha is sea or a large lake; a strip (at least 40 m long, 8 times longer than wide) that continues - another strip or the edge of the survey within 60 m - is a river or canal; anything else is a pond. The kinds are those of BDOT10k, so they can be compared (`check-water`). They describe shape: salinity and current are not measurable in these data.

| BDOT10k kind | area inside the survey | our map |
|---|---|---|
| sea (Gdansk) | 75.2 ha | sea or large lake 95%, not water 5% |
| flowing (near Wroclaw) | 2.71 ha | river or canal 59%, not water 41% |
| standing (Gdansk) | 0.17 ha | pond 72%, not water 28% |
| standing (near Wroclaw) | 0.76 ha | pond 3%, not water 96% |

- Where water is found, its kind agrees with the map: no sea called a river, no river called a pond. A 107 m long basin in a Gdansk park was called a river until the "continues" condition was added.
- The misses are misses of water, not of kind. The flowing water not found lies under tree crowns. The two mapped ponds near Wroclaw (0.06 and 0.68 ha) are covered with ground returns and are green all year in Sentinel-2: overgrown or dry, shown as trees and grass. Whether the map or the scan is out of date was not checked on the ground.
- Of our own "ponds" near Wroclaw (0.13 ha in small patches) only 19% lie at mapped water: puddles, unmapped pools or errors.
- **Watercourses from the shape of the terrain were tried and not adopted.** Depressions at least 0.3-0.8 m deep in an 11-31 m window, kept where long and narrow: at best 32-55% of mapped streams and ditches found while only 20-36% of the detected strips lay within 5 m of mapped water. Roadside ditches and hollows that no map shows cannot be told from errors without another reference.

## Forms of buildings and storeys (both areas)

Every modelled building gets a number of storeys (roof height minus 1 m, over 3 m), a roof form (flat, pitched, mixed) and a form from storeys and footprint (`forms.py`): tower block (9 storeys or more), block (4-8), large building or house (2-3 storeys, footprint over or under 400 m2), hall or low small building (1 storey, same split), irregular structure (no roof planes). Forms describe shape, not use. Compared with BDOT10k for mapped buildings that pair one-to-one with an object of ours (`check-forms`):

| | near Wroclaw | Gdansk |
|---|---|---|
| mapped buildings that pair one-to-one | 99 of 315 | 319 of 1303 |
| storeys equal to the mapped number | 79% of 96 | 74% of 308 |
| storeys within one | 100% | 88% |
| multi-family -> block or tower block | 0 of 5 | 94% of 163 |
| single-family -> house | 74% of 66 | 95% of 39 |
| outbuilding -> low small building | 82% of 17 | 90% of 20 |
| shops, department stores, warehouses -> hall | - | 29-57% of 31 |

- The storey estimate and the 400 m2 limit were fitted to these same pairs; the agreement is not an independent check.
- Near Wroclaw a quarter of single-family houses are single-storey and fall into "low small building"; the five multi-family buildings there have 2-3 storeys and are, by shape, houses. Use and shape are different things.
- Shops and warehouses are spread over hall, low small building and large building: one storey of 4-5 m is not always under the 5.5 m limit, and many are small.
- 10 multi-family blocks in Gdansk came out as "irregular structure": their roofs did not pass the plane test and were modelled as flat levels.
- **Only a quarter to a third of mapped buildings pair one-to-one.** The rest are found but merged with neighbours (terraces, blocks built wall to wall, a house with its outbuildings) or split. This, not the form, is now the main defect of the building objects.

## Transfer of a trained model between the two areas

Each model was applied, unchanged, to the result area of the other flight; a third model was trained on the training tiles of both. Agreement with the vendor on every seventh point of the result areas (11.4 M near Wroclaw, 10.0 M in Gdansk), feature set `lidar+nir+s2`:

| trained on | tested on | overall | F1 ground | F1 vegetation | F1 building |
|---|---|---|---|---|---|
| Wroclaw | Wroclaw | 99.3% | 0.995 | 0.997 | 0.915 |
| Gdansk | Wroclaw | 99.2% | 0.995 | 0.993 | 0.933 |
| both | Wroclaw | 99.0% | 0.993 | 0.997 | 0.924 |
| Gdansk | Gdansk | 97.4% | 0.973 | 0.994 | 0.956 |
| Wroclaw | Gdansk | 94.9% | 0.950 | 0.986 | 0.891 |
| both | Gdansk | 98.9% | 0.991 | 0.994 | 0.952 |

- **Transfer is not symmetric.** The city model works in the village as well as the village's own model (buildings even better: 0.933 against 0.915); the village model loses 2.5 points and 0.065 of building F1 in the city. The Gdansk training tiles hold 400 000 building points of many kinds, the Wroclaw ones 125 000 from farms and houses.
- **One model for both loses nothing** against either area's own model, and in Gdansk it gains 1.5 points overall: the Gdansk tiles have 351 water points to learn from, the joint sample adds the water of the other area.
- **Uncalibrated intensity is not what limits transfer.** Without raw intensity and the photo bands (32 of 39 features) the village model does worse in the city, not better (91.0%, building 0.817), and every model loses building F1 at home (0.846 and 0.881). The expectation that dropping them would help was wrong.
- Two areas, two directions: this says the classifier can transfer, not how far. The hand-made rules are a separate matter (see "Second area").

### One model for both areas, adopted

Both configs now list the training tiles of both runs (`[model] training`), so each trains the same model (800 000 points of ground and of vegetation, 526 000 of building, 252 000 of water). Everything downstream was recomputed for both areas. Local model -> joint model:

| | near Wroclaw | Gdansk |
|---|---|---|
| agreement with the vendor, all points | 99.3% -> 99.0% | 97.4% -> 98.9% |
| F1 building | 0.92 -> 0.924 | 0.956 -> 0.952 |
| F1 water | 0.08 -> 0.04 | 0.05 -> 0.97 |
| BDOT10k water shown as water | 47% -> 47% | 95% -> 99% |
| BDOT10k buildings found | 300 -> 297 of 312 | 796 -> 794 of 952 |
| OpenStreetMap buildings found | 427 -> 430 of 480 | 1109 -> 1114 of 1358 |
| mapped buildings that pair one-to-one | 99 -> 86 of 315 | 312 -> 308 of 1303 |
| collector roads shown as sealed | 74% -> 72% | 72% -> 74% |
| masts | 1 -> 1 | 3 -> 1 |

- The gain is the sea: the classifier itself now finds it (F1 0.97), where the local model had 351 water points to learn from. Near Wroclaw the classifier's water is as poor as before; the map's water there comes from the rules.
- Elsewhere the two models are within a point or two of each other, in both directions. Near Wroclaw fewer buildings pair one-to-one (the joint model merges neighbours a little more often), and in Gdansk two of the three masts are gone; neither was looked into.
- The tables in the sections above describe the local models.
