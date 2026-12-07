# Best hyper-parameters

The settings below are the per-dataset optima used for the numbers in the paper. Every value
is mean ± s.d. over the three seeds 800 / 801 / 802 and is reproducible with the released
code (`bdcd.py`, `head = bdcd`, i.e. the paper's own interaction layer).

---

## 1. Protocol common to every run

| item | value |
|---|---|
| epochs / warm-up | 101 / 20 (81 fine-tuning epochs) |
| optimiser | Adam, `lr = 2e-3`, batch 2048 (ASSIST, EEDI: 8192) |
| split | `train_test_split(test_size=0.2, random_state=seed)` |
| seeds | 800, 801, 802 |
| `--rho` (per-student dose cap) | 0.3 |
| `--max_edge_ratio` (global edge cap) | 0.5 |
| `--alpha_eq19` | 0.5 |
| `--pool_frac` | 1.0 |
| `--aggr` | `mean` (PISA's read-out default is `last`, so `--aggr mean` must be given) |
| `--pda_strategy` | `global` |
| pairing / candidate rule | pair exercises that share at least one concept; `perf` pools, co-occurrence ranking |
| embedding size | 32 |
| virtual-exercise init | `interp_raw` (Eq. 19 interpolation of the parent rows) |
| weight transfer | `emb_only` (embedding tables inherited, prediction heads re-initialised) |
| virtual rows in the BCE | included (`bce_virtual='include'`) |

The global cap is 0.5 in the paper while the CLI default is 0.2, so **always pass
`--max_edge_ratio 0.5`**. The per-student cap keeps its default of 0.3, so `--rho` may be
omitted.

---

## 2. Per-dataset optimum

| dataset | `lambda_orth` | `beta` | ACC | AUC | F1 | EO | EOD | AOD | SP |
|---|---|---|---|---|---|---|---|---|---|
| PISA | 0.5 | 1.0 | 0.7608 ± 0.0044 | 0.8460 ± 0.0044 | 0.7897 ± 0.0048 | **0.0269 ± 0.0134** | 0.0345 ± 0.0107 | 0.0265 ± 0.0070 | 0.1057 ± 0.0118 |
| ASSIST | 0.1 | 1.0 | 0.7246 ± 0.0008 | 0.7930 ± 0.0014 | 0.6660 ± 0.0033 | **0.0414 ± 0.0047** | 0.0414 ± 0.0047 | 0.0315 ± 0.0016 | 0.0811 ± 0.0072 |
| NIPS2020 (Eedi) | 0.5 | 6.0 | 0.7099 ± 0.0012 | 0.7775 ± 0.0009 | 0.7183 ± 0.0036 | **0.0182 ± 0.0023** | 0.1014 ± 0.0022 | 0.0598 ± 0.0006 | 0.0028 ± 0.0016 |
| SLP | 0.1 | 6.0 | 0.7934 ± 0.0011 | 0.8129 ± 0.0019 | 0.8546 ± 0.0012 | **0.0139 ± 0.0019** | 0.0505 ± 0.0119 | 0.0322 ± 0.0068 | 0.0444 ± 0.0016 |

```bash
python bdcd.py --dataset pisa   --data_root ./data --aggr mean --max_edge_ratio 0.5 \
    --lambda_orth 0.5 --beta 1.0 --seeds 800,801,802
python bdcd.py --dataset assist --data_root ./data --aggr mean --max_edge_ratio 0.5 \
    --lambda_orth 0.1 --beta 1.0 --seeds 800,801,802
python bdcd.py --dataset eedi   --data_root ./data --aggr mean --max_edge_ratio 0.5 \
    --lambda_orth 0.5 --beta 6.0 --seeds 800,801,802
python bdcd.py --dataset slp    --data_root ./data --aggr mean --max_edge_ratio 0.5 \
    --lambda_orth 0.1 --beta 6.0 --seeds 800,801,802
```

### How these four points were chosen

`lambda_orth` and `beta` were swept over `{0, 0.1, 0.5, 1, 3, 6} × {0, 0.1, 0.5, 1, 3, 6}`
(all other knobs fixed at the values above), and each dataset took the point with the
**lowest `EO` among the cells that had all three seeds**.

Two caveats worth stating:

* the selection used the reported test metrics (no separate validation split), so these are
  the paper's operating points, not a validated model-selection protocol;
* the neighbouring cells are within one seed-s.d. of the chosen point (e.g. PISA `(0.5, 1)`
  gives `EO = 0.0269` and `(1, 1)` gives `0.0270`), and `lambda_orth` is nearly flat over
  `[0, 1]` — most of the gain comes from `beta`.

For PISA and NIPS2020/Eedi the sweep is directly valid for this release, because their
q-matrices are one-hot and the pairing rule therefore selects exactly the same parent pairs.
The ASSIST and SLP sweep was run with the earlier "same primary concept" pairing; those two
rows above were **re-measured at the same `(lambda, beta)`** with the released code, but the
sweep itself was not repeated. Treat the ASSIST and SLP rows as the paper's operating points
re-measured under the released pairing rule.

### Why the four `beta` differ

`beta` weights the prediction-distribution alignment term, and its `EO`-optimal value is
dataset-dependent: 1.0 on PISA and ASSIST, 6.0 on NIPS2020 and SLP. `lambda_orth` only
fine-tunes within `[0, 1]`; values above 3 increase `EO` again on ASSIST and NIPS2020.

---

## 3. NIPS2020 / Eedi at `beta = 6`

`beta = 6` is the tuned value for this dataset — the upper end of the swept grid — and it is
stable across `lambda_orth`: `lambda_orth` 0.1 / 0.5 / 1.0 / 3.0 / 6.0 give `EO` 0.0188 /
0.0182 / 0.0184 / 0.0187 / 0.0187 (three seeds each). The row in §2 uses
`lambda_orth = 0.5`.

For reference, the per-dataset table in the paper also reports four standard CDM heads
(NCD / KaNCD / MIRT / IRT) on top of the same encoder. Those heads are **not** part of this
release; averaged over the four heads at `beta = 6` and five seeds they give
AUC 0.7666, ACC 0.7032, F1 0.7122, EO 0.0141, AOD 0.0594, SP 0.0096.
