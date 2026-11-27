# Results – 2011 flight (KRON86), run of 2026-11-27

Data: 13 tiles of job M-3334-010/11, LAS 1.2 point format 3, 92 M points, 18–25 pts/m². GPS timestamps put the flights on 12 and 14 July and 3–6 August 2011. Training area: 4 tiles (Paniowice), validation area: 9 tiles (Świniary).

All figures below are **agreement with the vendor classification** on the validation area, not accuracy against ground truth. Full reports: `data/out/KRON86_2011/report_*.md`.

## Ground filter

Own filter vs vendor class 2, per tile: recall 97.9–99.8%, precision 70–87%. Of the points we call ground, 94–99.9% are vendor ground or vendor "low vegetation" – i.e. the difference is where the 0–40 cm band is cut, not where the terrain is.

## Variants

| Variant | Agreement (95% CI) | ground/low | vegetation | building | water |
|---|---|---|---|---|---|
| `base`, lidar features (all points) | 97.2% (96.7–97.6) | 0.979 | 0.967 | 0.935 | 0.223 |
| `base`, lidar + RGB (every 10th point) | 97.3% (96.8–97.7) | 0.980 | 0.969 | 0.947 | 0.245 |
| hand-set rules, 4 thresholds | 96.0% (95.2–96.6) | 0.980 | 0.946 | 0.525 | 0.001 |
| everything = most frequent class | 62.7% | | | | |

Per-class values are F1.

`vendor` scheme, 6 classes (every 10th point): **91.4%** (90.7–92.1). F1: ground 0.926, low veg 0.806, medium veg 0.906, high veg 0.993, building 0.943, water 0.212.

## What the numbers say

1. **Buildings, vegetation and ground are reproduced well** on an area the model never saw (F1 0.94–0.98), and the gap to the training area is small (98.3% vs 97.2%).
2. **Water does not transfer**: F1 0.91 on the training area, 0.22 on validation. Training water is an open gravel-pit lake, validation water is a narrow river under trees and makes up 0.3% of points. Lidar alone is the wrong tool here; water should come from data voids or from a map layer (BDOT10k).
3. **Overall agreement hides the difference between methods.** Hand-set rules reach 96.0% vs 97.2% for the trained model, yet their building F1 is 0.53 vs 0.94. With 63% of points in one class, per-class figures are the ones to read.
4. **RGB adds almost nothing**: +0.1 pp overall, building F1 0.935 → 0.947, inside or at the edge of the confidence intervals. On these data, adding colour to the lidar features does not improve the result.
5. **Six classes: 91.4%.** 68% of all disagreement is ground ↔ low vegetation (5.8 of 8.6 pp), while high vegetation is at 0.993. The hard part is the 0–40 cm band, and it is a definition problem rather than a recognition problem.
6. **Feature importance**: height above ground dominates (F1 drop 0.24), then the share of multi-return pulses in a 4 m cell (0.08), height above the local terrain minimum (0.04) and mean intensity (0.02). The neighbourhood-geometry features (planarity etc.) contribute nothing measurable – and they are the most expensive step. Caveat: one tile, and permutation importance understates correlated features.

## Not yet known

- Real accuracy. The 300-point check sample is drawn (`data/out/KRON86_2011/sample/to_label.csv`) but not labelled; until it is, every number here is agreement with a vendor product of unknown quality.
- How the model transfers to the 2019, 2022, 2024 and 2025 flights of the same area.
- Whether dropping the geometry features changes anything (it should make processing several times faster).
