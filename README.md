# COT5615 classification project

Hand-written Newton–CG for binary sigmoid and multiclass softmax regression.
Hessian–vector products are used without forming the full Hessian. Softmax uses
the sum-to-zero gauge (class weights in each row sum to zero).

| Path | Role |
| --- | --- |
| `implementations/sigmoid.py` | Binary sigmoid Newton–CG |
| `implementations/softmax.py` | Multiclass softmax Newton–CG |
| `experiments/run_standard.py` | Standard-model experiments, median timings, PNG plots |
| `test/test_classifiers.py` | Finite-difference / gauge numerical checks |
| `results/` | Generated tables and plots (see `results/README.md`) |
| `download_datasets.py` | Writes CSVs into `datasets/` |
| `LR_weights_bias_CG_Armijo_class.py` | Professor binary demo (synthetic data) |

scikit-learn is used only to load data, preprocess, evaluate log loss, and run
comparison solvers (`sag`, `newton-cg`).

## Set up

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pinned versions in `requirements.txt` were checked with Python 3.10.12.

## Download the datasets

```bash
python download_datasets.py
```

| CSV file | Task | Student model |
| --- | --- | --- |
| `digits_binary.csv` | Digits 0 versus 1 | Binary sigmoid |
| `breast_cancer.csv` | Breast Cancer Wisconsin | Binary sigmoid |
| `digits_multiclass.csv` | All ten digits | Multiclass softmax |
| `wine.csv` | Three wine classes | Multiclass softmax |

## Numerical checks

```bash
python test/test_classifiers.py
```

## Standard experiments (tables + plots)

```bash
python experiments/run_standard.py
```

This runs student Newton–CG plus scikit-learn `sag` and `newton-cg` on all four
datasets. Timing uses **R = 5** repeats and reports the **median** wall-clock
time. Objectives use the student summed loss with `lambda = 1`; sklearn uses
`C = 1/lambda` so the objectives match.

**Outputs:**

- `results/tables/summary.csv` — metrics for every dataset × method
- `results/plots/<dataset>_objective_vs_outer.png`
- `results/plots/<dataset>_objective_vs_hvp.png`
- `results/plots/<dataset>_objective_vs_time.png` — student curve; sklearn
  finals marked at their median times

See `results/README.md` for the same map.

To keep a terminal log:

```bash
python experiments/run_standard.py 2>&1 | tee results/run_log.txt
```

A convergence warning from scikit-learn means that comparison should not be
treated as a converged run.

## Professor demo

```bash
python LR_weights_bias_CG_Armijo_class.py
```
