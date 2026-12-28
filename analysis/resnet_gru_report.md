# EXP-003 | ResNet-18 + GRU

Does the order of five frames improve behavior classification for a tracked bird?

## Reproduction

Run `python scripts/eval_resnet_gru.py` from the project root after building the RQ2 anchors and combining visual features. The original linear scores below come from `analysis/rq2_visual_metrics_by_fold.csv`. Outputs are local under `analysis/resnet_gru/`.

## Design

- Setup 1, 12 videos, 20,515 anchors. Same 3x expanded RGB crop and frozen ResNet-18 features as E7/E8. Five offsets at -10, -5, 0, 5, 10 frames at 25 fps.
- Fit PCA (512 to 128) and channel standardization on training frames only. Use a single GRU layer (64 hidden units) and a seven-class linear head on the final hidden state.
- Train for 10 epochs with AdamW (lr 0.001, batch size 512), inverse-frequency cross-entropy, seeds 20261228 through 20261230. Fixed hyperparameters, no test-based checkpoint selection.
- Match initialization and batch order across conditions. Shuffle once per anchor in both train and test using the E8 permutations. Compare within each model family. Scaling and readout also differ between the two families.

## Six-class macro-F1

Average over seeds, then over held-out videos for within-age LOVO. Cross-age scores pool the four target videos. Delta is GRU ordered minus shuffled, in percentage points.

| Train | Test | E7 LR | E8 LR | GRU ordered | GRU shuffled | Delta (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 17 | 0.2520 | 0.2636 | 0.2266 | 0.2328 | -0.62 |
| 10 | 24 | 0.1804 | 0.2110 | 0.1312 | 0.1328 | -0.16 |
| 17 | 10 | 0.3001 | 0.3153 | 0.3627 | 0.3566 | +0.60 |
| 17 | 24 | 0.2395 | 0.2380 | 0.2401 | 0.2353 | +0.47 |
| 24 | 10 | 0.3124 | 0.3305 | 0.3657 | 0.3712 | -0.55 |
| 24 | 17 | 0.2807 | 0.2864 | 0.3094 | 0.3028 | +0.67 |
| 10 | 10 | 0.3512 | 0.3691 | 0.3140 | 0.3147 | -0.07 |
| 17 | 17 | 0.3431 | 0.3420 | 0.3341 | 0.3297 | +0.44 |
| 24 | 24 | 0.2880 | 0.2941 | 0.2804 | 0.2857 | -0.54 |

## Within-age consistency

Videos with higher ordered macro-F1 after averaging three seeds:

- Day 10: 1/4, range -1.15 to +1.81 pp.
- Day 17: 3/4, range -0.49 to +1.22 pp.
- Day 24: 1/4, range -1.11 to +0.24 pp.

Only four held-out videos per age. Seeds repeat training on the same videos. Shuffling also changes the position of the labeled center frame. Interpret these results as exploratory. Gate 2 remains FAIL and RQ3 remains on hold.
