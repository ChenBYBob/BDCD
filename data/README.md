# Data format

No dataset is redistributed with this release. Each benchmark has to be obtained from its
original provider and converted into three CSV files:

```
<data_root>/<dataset>/
    response.csv  node_features.csv  q_matrix.csv
```

## response.csv

The interaction log.

| column | type | meaning |
|---|---|---|
| `user_id` | int | student id, dense `0 … n_students-1` |
| `item_id` | int | exercise id, dense `0 … n_items-1` |
| `score` | int or float | `0`/`1` for binary correctness; graded credit allowed (see SLP) |

Extra columns are ignored. The rows are split 80 / 20 into train / test with
`train_test_split(test_size=0.2, random_state=seed)`.

## node_features.csv

One row per student; only the grouping column is used.

| column | type | meaning |
|---|---|---|
| `user_id` | int | must match `response.csv` |
| `ses_level` | int | socio-economic stratum used by the fairness terms |

`ses_level` does not have to be contiguous: the loader maps the observed values to dense
group ids, and `-1` ("unknown SES") keeps its own group.

## q_matrix.csv

One row per exercise; the first column is the exercise id, every other column is one
concept (`0`/`1`, multi-label allowed). Column names are free.

| column | type |
|---|---|
| `item_id` | int, all `0 … n_items-1` |
| further columns | `0`/`1` concept membership |

## The four benchmarks

| `--dataset` | students | exercises | concepts | responses | `ses_level` |
|---|---|---|---|---|---|
| `pisa` (PISA 2018) | 4,053 | 190 | 4 | 45,457 | 0–3 |
| `assist` (ASSISTments 2017) | 1,706 | 4,117 | 102 | 392,608 | −1, 1–4 |
| `eedi` (Eedi / NIPS2020) | 4,918 | 902 | 52 | 1,382,394 | 0–1 |
| `slp` (SLP) | 4,668 | 226 | 32 | 582,560 | −1, 0–5 |

SLP is the only benchmark with graded responses; the metrics binarise it at `score >= 0.5`
automatically.
