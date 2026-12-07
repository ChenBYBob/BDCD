# BDCD

Reference implementation of BDCD — balanced distribution learning for fair cognitive
diagnosis.

## Requirements

Python 3.10, PyTorch 2.5, PyTorch Geometric 2.7.

```bash
pip install -r requirements.txt
```

## Data

No data is included. Put every dataset in its own directory:

```
<data_root>/<dataset>/
    response.csv        user_id, item_id, score
    node_features.csv   user_id, ses_level
    q_matrix.csv        item_id, <one column per concept>
```

`--data_root` points at the parent of these directories; `--dataset` is one of
`pisa`, `assist`, `eedi`, `slp`. Column ranges and the shape of the four benchmarks are in
`data/README.md`.

## Run

```bash
# PISA
python bdcd.py --dataset pisa --data_root ./data --out_dir ./results \
    --aggr mean --max_edge_ratio 0.5 --lambda_orth 0.5 --beta 1.0 --seeds 800,801,802

# ASSISTments
python bdcd.py --dataset assist --data_root ./data --out_dir ./results \
    --aggr mean --max_edge_ratio 0.5 --lambda_orth 0.1 --beta 1.0 --seeds 800,801,802

# NIPS2020 / Eedi
python bdcd.py --dataset eedi --data_root ./data --out_dir ./results \
    --aggr mean --max_edge_ratio 0.5 --lambda_orth 0.5 --beta 6.0 --seeds 800,801,802

# SLP
python bdcd.py --dataset slp --data_root ./data --out_dir ./results \
    --aggr mean --max_edge_ratio 0.5 --lambda_orth 0.1 --beta 6.0 --seeds 800,801,802
```

All four at once:

```bash
bash scripts/run.sh ./data ./results
```

Each invocation writes `results/BDCD_<dataset>.csv` (one row per seed) and prints the
mean ± s.d. of the aggregate metrics. The values above are the per-dataset settings of the
paper; their expected metrics are in `configs/BEST_PARAMS.md`.

## License

MIT — see `LICENSE`. Chen Boyan, Guangxi Normal University — chenboyan@stu.gxnu.edu.cn
