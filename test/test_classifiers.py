"""Numerical checks and dataset experiments for the two student solvers.

Run from the repository root: python3 test/test_classifiers.py
Reads the CSV files created by download_datasets.py. Plots are intentionally disabled.
"""

from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from softmax import SoftmaxNewtonCG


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


def datasets():
    root = Path(__file__).resolve().parents[1] / "datasets"
    for name in ("digits_binary", "breast_cancer", "digits_multiclass", "wine"):
        path = root / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run python3 download_datasets.py"
            )
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        yield name, data[:, :-1], data[:, -1].astype(int)


def prepare(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    return (
        np.column_stack((np.ones(len(X_train)), X_train)),
        np.column_stack((np.ones(len(X_test)), X_test)),
        y_train,
        y_test,
    )


def experiment(lam=1.0):
    """Compare equivalent summed losses; scikit-learn C = 1 / lambda."""
    for name, X, y in datasets():
        X_train, X_test, y_train, y_test = prepare(X, y)
        classes, counts = np.unique(y_train, return_counts=True)
        K = len(classes)
        print(
            f"\n{name}: features={X_train.shape[1]-1}, train={len(y_train)}, class_counts={dict(zip(classes, counts))}"
        )
        binary = K == 2
        if binary:
            model = Newton_CG_Logistic_Regression(y_train, X_train, lam)
            start = time.perf_counter()
            w, history = newton_cg_optimize(model, np.zeros(X_train.shape[1]))
            elapsed = time.perf_counter() - start
            objective = model.objective(w)
            gradient_norm = np.linalg.norm(model.gradient_and_curvature(w)[0])
            probabilities = model.sigmoid(X_test @ w)
            student_cg = model.total_cg_iterations
            evaluation_counts = model.counts.copy()
        else:
            model = SoftmaxNewtonCG(X_train, y_train, K, lam)
            start = time.perf_counter()
            w, info = model.optimize()
            elapsed = time.perf_counter() - start
            objective = model.objective(w)
            gradient_norm = np.linalg.norm(model.gradient_and_probabilities(w)[0])
            probabilities = np.exp(
                X_test @ w - np.max(X_test @ w, axis=1, keepdims=True)
            )
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            student_cg = info["total_cg_iterations"]
            evaluation_counts = info["counts"]
        print(
            f"student Newton-CG: objective={objective:.6g}, |gradient|={gradient_norm:.3g}, "
            f"test log_loss={log_loss(y_test, probabilities):.6g}, seconds={elapsed:.3f}, "
            f"CG={student_cg}, evaluations={evaluation_counts}"
        )

        # sklearn minimizes mean loss + ||coef||^2/(2 C N), equivalent
        # after multiplication by N to our summed loss with lambda = 1/C.
        for solver in ("sag", "newton-cg"):
            baseline = LogisticRegression(
                C=1 / lam,
                solver=solver,
                fit_intercept=True,
                max_iter=20000 if solver == "sag" else 2000,
                tol=1e-7,
                random_state=7,
            )
            start = time.perf_counter()
            baseline.fit(X_train[:, 1:], y_train)
            elapsed = time.perf_counter() - start
            if binary:
                bw = np.r_[baseline.intercept_[0], baseline.coef_[0]]
                baseline_objective = model.objective(bw)
                baseline_gradient = np.linalg.norm(model.gradient_and_curvature(bw)[0])
            else:
                bw = np.vstack((baseline.intercept_, baseline.coef_.T))
                baseline_objective = model.objective(bw)
                baseline_gradient = np.linalg.norm(
                    model.gradient_and_probabilities(bw)[0]
                )
            print(
                f"sklearn {solver}: objective={baseline_objective:.6g}, "
                f"|gradient|={baseline_gradient:.3g}, "
                f"test log_loss={log_loss(y_test, baseline.predict_proba(X_test[:, 1:])):.6g}, "
                f"seconds={elapsed:.3f}, iterations={baseline.n_iter_[0]}"
            )

        # Plotting stays disabled until the experiment and timing protocol are ready.
        # plt.plot([row["outer"] for row in info["history"]],
        #          [row["objective"] for row in info["history"]])


if __name__ == "__main__":
    numerical_checks()
    experiment()
