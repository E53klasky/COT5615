"""Numerical checks for the student Newton–CG solvers.

Run from the repository root:

  python test/test_classifiers.py

For the full standard-model experiment tables and PNG plots, run:

  python experiments/run_standard.py

Outputs land in results/tables/ and results/plots/ (see results/README.md).
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression
from softmax import SoftmaxNewtonCG
from arctan import Newton_CG_Atan_Classifier


def numerical_checks():
    """Compare analytic derivatives with centered finite differences."""
    rng = np.random.default_rng(7)
    X = np.column_stack((np.ones(9), rng.normal(size=(9, 4))))
    for classes in (2, 3):
        y = rng.integers(classes, size=len(X))
        if classes == 2:
            model = Newton_CG_Logistic_Regression(y, X, lam=0.7)
            w, v = rng.normal(size=(2, X.shape[1]))
            gradient, curvature = model.gradient_and_curvature(w)
            hv = model.hessian_vector_product(v, curvature)
            gradient_at = lambda a: model.gradient_and_curvature(a)[0]

            atan_model = Newton_CG_Atan_Classifier(y, X, lam=0.7)
            atan_grad, atan_curv = atan_model.gradient_and_curvature(w)
            step = 1e-5
            atan_hv = atan_model.hessian_vector_product(v, atan_curv)
            atan_grad_at = lambda a: atan_model.gradient_and_curvature(a)[0]
            atan_finite_slope = (
                atan_model.objective(w + step * v) - atan_model.objective(w - step * v)
            ) / (2 * step)
            assert np.allclose(
                atan_finite_slope, np.sum(atan_grad * v), rtol=1e-5, atol=1e-6
            )
            atan_finite_hv = (
                atan_grad_at(w + step * v) - atan_grad_at(w - step * v)
            ) / (2 * step)
            assert np.allclose(atan_finite_hv, atan_hv, rtol=1e-5, atol=1e-6)
            continue
        else:
            model = SoftmaxNewtonCG(X, y, classes, lam=0.7)
            w = model.project(rng.normal(size=(X.shape[1], classes)))
            v = model.project(rng.normal(size=w.shape))
            gradient, probabilities = model.gradient_and_probabilities(w)
            hv = model.hessian_vector_product(v, probabilities)
            gradient_at = lambda a: model.gradient_and_probabilities(a)[0]
            assert np.allclose(w.sum(axis=1), 0)
            assert np.allclose(gradient.sum(axis=1), 0)
            assert np.allclose(hv.sum(axis=1), 0)
            assert np.allclose(probabilities.sum(axis=1), 1)
            assert np.allclose(
                model.probabilities(w),
                model.probabilities(w + rng.normal(size=(X.shape[1], 1))),
            )
        step = 1e-5
        finite_slope = (
            model.objective(w + step * v) - model.objective(w - step * v)
        ) / (2 * step)
        assert np.allclose(finite_slope, np.sum(gradient * v), rtol=1e-5, atol=1e-6)
        finite_hv = (gradient_at(w + step * v) - gradient_at(w - step * v)) / (2 * step)
        assert np.allclose(finite_hv, hv, rtol=1e-5, atol=1e-6)
    print("Finite-difference gradient, HVP, and gauge checks passed.")
    print("For tables and plots, run: python experiments/run_standard.py")


if __name__ == "__main__":
    numerical_checks()
