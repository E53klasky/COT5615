# COT5615 classification project

This repository has hand-written Newton–CG implementations for binary sigmoid
regression and multiclass softmax regression. They compute Hessian–vector
products without forming the full Hessian. The softmax implementation uses the
sum-to-zero gauge, meaning the class weights in each row sum to zero.

The professor-provided binary example remains in
`LR_weights_bias_CG_Armijo_class.py`. The experiment runner uses the adapted
copy in `implementations/sigmoid.py` so it can count objective, gradient, and
Hessian–vector evaluations. `implementations/softmax.py` contains the
multiclass implementation. scikit-learn is used only to load data, preprocess
it, evaluate log loss, and run comparison solvers.

## Set up

From the repository root, create a Python environment and install the
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have an environment with NumPy, pandas, and scikit-learn,
activate it and install only any missing packages.

The four-dataset run was checked with Python 3.10.12, NumPy 1.26.4,
pandas 2.3.3, and scikit-learn 1.7.2. `requirements.txt` pins these package
versions. Check the versions in your active environment with:

```bash
python -c "import sys, numpy, pandas, sklearn; print(sys.version.split()[0], numpy.__version__, pandas.__version__, sklearn.__version__)"
```

## Download the datasets

```bash
python download_datasets.py
```

The script loads datasets bundled with scikit-learn and saves four CSV files
in `datasets/`. No separate website download is needed. Git ignores that
directory.

| CSV file | Task | Student model |
| --- | --- | --- |
| `digits_binary.csv` | Digits 0 versus 1 | Binary sigmoid |
| `breast_cancer.csv` | Breast Cancer Wisconsin | Binary sigmoid |
| `digits_multiclass.csv` | All ten digits | Multiclass softmax |
| `wine.csv` | Three wine classes | Multiclass softmax |

## Test the code and get results

```bash
python test/test_classifiers.py
```

The runner first uses finite differences to check each gradient and
Hessian–vector product. It also checks the softmax gauge. It then makes a
stratified training/test split, standardizes features using training-set
statistics only, and runs the appropriate student solver plus scikit-learn
`sag` and `newton-cg` on each dataset. It prints feature and class counts,
training objective, final gradient norm, test log loss, runtime, iterations,
and student evaluation counts. The plotting calls are commented out.

To save the terminal output, including solver warnings, run:

```bash
python test/test_classifiers.py 2>&1 | tee results.txt
```

The script currently performs one timing run per method. Timing medians and
convergence plots required for the final report still need to be added.
In the checked run, the mathematical checks passed and all four `sag`
comparisons completed without convergence warnings. A run that does show a
convergence warning should not be treated as a converged comparison.

The checked run produced the following rounded training objectives. These are
single-run checks, not the final repeated timing results:

| Dataset | Student Newton–CG | scikit-learn `sag` | scikit-learn `newton-cg` |
| --- | ---: | ---: | ---: |
| Digits 0 versus 1 | 2.98625 | 2.98625 | 2.98625 |
| Breast Cancer | 31.6517 | 31.6517 | 31.6517 |
| All ten digits | 95.5465 | 95.5465 | 95.5465 |
| Wine | 9.87796 | 9.87796 | 9.87796 |

The student objectives sum the per-example losses and add
`lambda/2 * ||weights_without_bias||^2`. For the equivalent scikit-learn
objective, the tester sets `C = 1/lambda`; both use the same unpenalized bias.

To run the professor's original binary demonstration separately, use:

```bash
python LR_weights_bias_CG_Armijo_class.py
```

That demonstration generates synthetic data. The four dataset experiments
are run by `test/test_classifiers.py`.
