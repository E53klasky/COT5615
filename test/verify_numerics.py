"""Detailed reproducible numerical audit. Run: python test/verify_numerics.py"""

from pathlib import Path
import csv
import inspect
import sys

import numpy as np
from sklearn._loss.loss import HalfBinomialLoss, HalfMultinomialLoss
from sklearn.linear_model._linear_loss import LinearModelLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from arctan import NewtonCGArctanRegression
from softmax import SoftmaxNewtonCG


def errors(actual, reference):
    absolute = float(np.linalg.norm(actual - reference))
    relative = absolute / max(
        1.0, float(np.linalg.norm(actual)), float(np.linalg.norm(reference))
    )
    return absolute, relative


def full_gradient_difference(objective, w, step=1e-5):
    result = np.empty_like(w)
    for index in np.ndindex(w.shape):
        basis = np.zeros_like(w)
        basis[index] = step
        result[index] = (objective(w + basis) - objective(w - basis)) / (2 * step)
    return result


def check_model(name, model, w, v):
    if isinstance(model, SoftmaxNewtonCG):
        grad = lambda a: model.gradient_and_probabilities(a)[0]
        g, z = model.gradient_and_probabilities(w)
        hv = model.hessian_vector_product(v, z)
    else:
        grad = lambda a: model.gradient_and_curvature(a)[0]
        g, curvature = model.gradient_and_curvature(w)
        hv = model.hessian_vector_product(v, curvature)
    finite_g = full_gradient_difference(model.objective, w)
    step = 1e-5
    finite_hv = (grad(w + step * v) - grad(w - step * v)) / (2 * step)
    ga, gr = errors(g, finite_g)
    ha, hr = errors(hv, finite_hv)
    assert gr < 1e-6 and hr < 1e-6, (name, ga, gr, ha, hr)
    return dict(
        model=name,
        gradient_absolute_error=ga,
        gradient_relative_error=gr,
        hvp_absolute_error=ha,
        hvp_relative_error=hr,
    )


def main():
    rng = np.random.default_rng(7)
    X = np.column_stack((np.ones(13), rng.normal(size=(13, 4))))
    y = rng.integers(0, 2, len(X))
    rows = []
    for name, cls in (
        ("sigmoid", Newton_CG_Logistic_Regression),
        ("arctan", NewtonCGArctanRegression),
    ):
        model = cls(y, X, 0.7)
        w, v = rng.normal(size=(2, X.shape[1])) * 0.3
        rows.append(check_model(name, model, w, v))
        if name == "arctan":
            u = X @ w
            phi_expected = u / 2 + (
                u * np.arctan(u) - np.log1p(u * u) / 2
            ) / np.pi
            assert model.phi_star(0.0) == 0.0
            assert np.allclose(model.phi_star(u), phi_expected)
            assert np.isclose(
                model.objective(w),
                np.sum(phi_expected - y * u)
                + 0.35 * np.dot(w[1:], w[1:]),
            )
            expected_probability = 0.5 + np.arctan(u) / np.pi
            expected_curvature = 1.0 / (np.pi * (1.0 + u * u))
            gradient, curvature = model.gradient_and_curvature(w)
            assert np.allclose(
                gradient, X.T @ (expected_probability - y)
                + 0.7 * model.without_bias(w)
            )
            assert np.allclose(curvature, expected_curvature)
            assert np.allclose(
                model.hessian_vector_product(v, curvature),
                X.T @ (expected_curvature * (X @ v))
                + 0.7 * model.without_bias(v),
            )
            assert np.all(curvature > 0)
        zero = cls(y, X, 0)
        bias_only = np.zeros(X.shape[1])
        bias_only[0] = 1.3
        assert np.isclose(model.objective(bias_only), zero.objective(bias_only))
        assert np.allclose(
            model.gradient_and_curvature(bias_only)[0],
            zero.gradient_and_curvature(bias_only)[0],
        )
        probe = rng.normal(size=X.shape[1])
        probe[0] = 0.8
        assert np.allclose(
            model.hessian_vector_product(
                probe, model.gradient_and_curvature(bias_only)[1]
            ),
            zero.hessian_vector_product(
                probe, zero.gradient_and_curvature(bias_only)[1]
            )
            + model.lam * model.without_bias(probe),
        )
        extreme = np.array([-1e6, 1e6])
        p = cls.sigmoid(extreme) if name == "sigmoid" else cls.probability(extreme)
        assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
        for label in (0, 1):
            extreme_model = cls(
                np.full(2, label), np.column_stack((np.ones(2), extreme)), 0.7
            )
            ew = np.array([0.0, 1.0])
            assert np.isfinite(extreme_model.objective(ew))
            assert np.all(np.isfinite(extreme_model.gradient_and_curvature(ew)[0]))
            assert np.all(np.isfinite(extreme_model.gradient_and_curvature(ew)[1]))

    yc = rng.integers(0, 3, len(X))
    multiclass = SoftmaxNewtonCG(X, yc, 3, 0.7)
    W = multiclass.project(rng.normal(size=(X.shape[1], 3)) * 0.3)
    V = multiclass.project(rng.normal(size=W.shape) * 0.3)
    rows.append(check_model("softmax", multiclass, W, V))
    # scikit-learn 1.7.2 private loss is used only for this pinned-version audit.
    # It averages the data loss and uses lambda/n for its L2 coefficient.
    n = len(X)
    binary_model = Newton_CG_Logistic_Regression(y, X, 0.7)
    binary_w = rng.normal(size=X.shape[1]) * 0.2
    sklearn_binary = LinearModelLoss(HalfBinomialLoss(), fit_intercept=True)
    sklearn_binary_value = n * sklearn_binary.loss(
        np.r_[binary_w[1:], binary_w[0]],
        X[:, 1:],
        y.astype(float),
        l2_reg_strength=0.7 / n,
    )
    assert np.isclose(binary_model.objective(binary_w), sklearn_binary_value)
    sklearn_multi = LinearModelLoss(
        HalfMultinomialLoss(n_classes=3), fit_intercept=True
    )
    sklearn_multi_value = n * sklearn_multi.loss(
        np.column_stack((W[1:].T, W[0])),
        X[:, 1:],
        yc.astype(float),
        l2_reg_strength=0.7 / n,
    )
    assert np.isclose(multiclass.objective(W), sklearn_multi_value)
    g, z = multiclass.gradient_and_probabilities(W)
    hv = multiclass.hessian_vector_product(V, z)
    direction, _, _ = multiclass.conjugate_gradient(
        lambda A: multiclass.hessian_vector_product(A, z), -g, 100, 1e-8
    )
    for A in (W, g, hv, direction):
        assert np.max(np.abs(A.sum(axis=1))) < 1e-10
    assert np.allclose(
        multiclass.probabilities(W),
        multiclass.probabilities(W + rng.normal(size=(X.shape[1], 1))),
    )
    extreme_X = np.array([[1.0, 1e6], [1.0, -1e6]])
    for label in (0, 1, 2):
        extreme_model = SoftmaxNewtonCG(extreme_X, np.full(2, label), 3, 0.7)
        extreme_W = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]])
        assert np.isfinite(extreme_model.objective(extreme_W))
        assert np.all(
            np.isfinite(extreme_model.gradient_and_probabilities(extreme_W)[0])
        )
        assert np.all(np.isfinite(extreme_model.probabilities(extreme_W)))
    zero = SoftmaxNewtonCG(X, yc, 3, 0)
    bias_only = np.zeros_like(W)
    bias_only[0] = [0.1, -0.2, 0.1]
    assert np.isclose(multiclass.objective(bias_only), zero.objective(bias_only))
    assert np.allclose(
        multiclass.gradient_and_probabilities(bias_only)[0],
        zero.gradient_and_probabilities(bias_only)[0],
    )
    probe = multiclass.project(rng.normal(size=W.shape))
    assert np.allclose(
        multiclass.hessian_vector_product(probe, multiclass.probabilities(bias_only)),
        zero.hessian_vector_product(probe, zero.probabilities(bias_only))
        + multiclass.lam * multiclass.without_bias(probe),
    )
    # Source audit: both optimizers pass only HVP callables to CG.
    assert "hessian_vector_product" in inspect.getsource(newton_cg_optimize)
    assert "hessian_vector_product" in inspect.getsource(SoftmaxNewtonCG.optimize)
    assert "np.linalg.solve" not in inspect.getsource(newton_cg_optimize)
    assert "np.linalg.solve" not in inspect.getsource(SoftmaxNewtonCG.optimize)

    path = ROOT / "results" / "tables" / "numerical_verification.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(
        "Bias exclusion, extreme-score stability, gauge, sklearn loss equivalence, and matrix-free source checks passed."
    )


if __name__ == "__main__":
    main()
