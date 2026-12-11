# COT5615 classification project

Hand-written Newton–CG for binary sigmoid, binary arctan, and multiclass softmax regression.
Hessian–vector products are used without forming the full Hessian. Softmax uses
the sum-to-zero gauge (class weights in each row sum to zero).

| Path | Role |
| --- | --- |
| `implementations/sigmoid.py` | Binary sigmoid Newton–CG |
| `implementations/arctan.py` | Binary arctan convex activation Newton–CG |
| `implementations/softmax.py` | Multiclass softmax Newton–CG |
| `experiments/run_standard.py` | Standard-model experiments, median timings, PNG plots |
| `experiments/run_arctan.py` | Matched binary activation experiments and calibration |
| `test/test_classifiers.py` | Finite-difference / gauge numerical checks |
| `test/verify_numerics.py` | Detailed numerical audit and error CSV |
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
python test/verify_numerics.py
```

The detailed audit records absolute and relative central-difference errors
for gradients and HVPs. It also checks bias regularization, extreme scores,
the softmax gauge and Newton direction, matrix-free optimizer calls, and
objective equivalence against scikit-learn 1.7.2's loss at arbitrary weights.

## Standard experiments (tables + plots)

```bash
python experiments/run_standard.py
python experiments/run_arctan.py
```

Wall-clock measurements depend on the machine and its normal thread configuration.

This runs student Newton–CG plus scikit-learn `sag` and `newton-cg` on all four
datasets. Timing uses **R = 5** repeats and reports the **median** wall-clock
time. Objectives use the student summed loss with `lambda = 1`; sklearn uses
`C = 1/lambda` so the standard objectives match. The binary activation runs
use identical stratified 75/25 splits (seed 7), train-fitted standardization,
lambda, and optimizer tolerances. They compare each activation's objective
gap to its own final value, because the raw objectives represent different
training losses. Timing medians use five additional fits per model.
The arctan training loss is `phi_star(u) - y*u`, with
`phi_star(u) = u/2 + [u*atan(u) - log(1+u²)/2]/pi` and `phi_star(0)=0`.
Test log-loss is evaluated with the resulting probabilities only.

**Outputs:**

- `results/tables/summary.csv` — metrics for every dataset × method
- `results/tables/dataset_information.csv` — split sizes, class distributions,
  dimensions, and training-only scaling audit
- `results/tables/numerical_verification.csv` — gradient and HVP errors
- `results/tables/activation_summary.csv` — binary activation metrics and work
- `results/plots/<dataset>_objective_vs_outer.png`
- `results/plots/<dataset>_objective_vs_hvp.png`
- `results/plots/<dataset>_objective_vs_time.png` — student curve; sklearn
  full observed scikit-learn histories (with observation overhead)
- `results/plots/<binary_dataset>_activation_gap_vs_{outer,hvp,time}.png`
- `results/plots/<binary_dataset>_calibration.png`

See `results/README.md` for the same map.

To keep a terminal log:

```bash
python experiments/run_standard.py 2>&1 | tee results/run_log.txt
```

A convergence warning from scikit-learn means that comparison should not be
treated as a converged run.

## scikit-learn comparison details

For unweighted samples, scikit-learn 1.7.2 minimizes average logistic or
multinomial cross-entropy plus `||coef||²/(2 C n_train)`. Multiplying by
`n_train` gives our summed loss plus `lambda ||coef||²/2` when `C=1/lambda`.
With `fit_intercept=True`, both `sag` and `newton-cg` leave the intercept
unpenalized. Our first augmented feature is that intercept. scikit-learn's
`n_iter_` reports SAG passes/epochs or Newton-CG outer iterations. The standard experiment now observes the actual private solver loops: Newton-CG
records CG attempts and HVP calls, and SAG records each epoch from an observation-only
build of the installed Cython source. See [instrumentation details](experiments/INSTRUMENTATION.md).
SAG CG/HVP fields are `N/A`. Its objective/gradient evaluation counters and both
sklearn solvers' precise termination reasons remain unavailable. Time curves use
observed-run timestamps; runtime medians use five ordinary uninstrumented fits.

The overview's nonstandard multiclass classifier needs an activation and loss
definition from the instructor before implementation.

## Professor demo

```bash
python LR_weights_bias_CG_Armijo_class.py
```

## Final report audit

See [results/FINAL_AUDIT.md](results/FINAL_AUDIT.md) for the comparison against
`COT5615_Logistic_Regression_Project.pdf`, updated results, exact stable arctan
formula, and report correction notes. Run `python test/final_audit.py` for
additional symmetry, gauge, counter, and safeguard verification.

## Instrumented standard comparisons

After installing requirements, activate the environment and run normally:

```bash
source .venv/bin/activate
python3 test/test_sklearn_observer.py
python3 experiments/run_standard.py
```

The first invocation builds the SAG epoch observer and requires a C compiler and
Python development headers. Build artifacts are cached in `.sklearn_observer/`.
There are no explicit BLAS thread restrictions. Each standard solver history is
saved to `results/tables/<dataset>_<method>_history.csv`. The observed coefficients
and iteration counts are checked against stock fits for every dataset and solver.
