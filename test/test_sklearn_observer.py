"""Verify observed sklearn fits and intermediate states against stock fits."""

from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from sklearn_observer import Observer
from sklearn.utils import optimize
from sklearn.linear_model import _logistic, _sag


def main():
    rng = np.random.default_rng(31)
    for classes in (2, 3):
        X = rng.normal(size=(70, 6))
        y = np.arange(70) % classes
        for solver in ("sag", "newton-cg"):
            params = dict(solver=solver, C=1.0, tol=1e-7, max_iter=2000, random_state=7)
            stock = LogisticRegression(**params).fit(X, y)
            observer = Observer(solver)
            old = (_logistic._newton_cg, optimize._cg, _sag.sag64)
            with observer.installed():
                fitted = LogisticRegression(**params).fit(X, y)
            assert old == (_logistic._newton_cg, optimize._cg, _sag.sag64)
            np.testing.assert_allclose(
                fitted.coef_, stock.coef_, rtol=1e-12, atol=1e-13
            )
            np.testing.assert_allclose(
                fitted.intercept_, stock.intercept_, rtol=1e-12, atol=1e-13
            )
            np.testing.assert_array_equal(fitted.n_iter_, stock.n_iter_)
            assert len(observer.snapshots) == int(stock.n_iter_[0]) + 1
            assert all(
                a["elapsed_seconds"] <= b["elapsed_seconds"]
                for a, b in zip(observer.snapshots, observer.snapshots[1:])
            )
            for k in (1, 2):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    prefix = LogisticRegression(**dict(params, max_iter=k)).fit(X, y)
                snap = observer.snapshots[k]
                if solver == "sag":
                    coef = snap["coef"].T
                    intercept = snap["intercept"]
                elif classes == 2:
                    coef = snap["coef"][:-1][None, :]
                    intercept = snap["coef"][-1:]
                else:
                    matrix = snap["coef"].reshape((classes, -1), order="F")
                    coef = matrix[:, :-1]
                    intercept = matrix[:, -1]
                np.testing.assert_allclose(coef, prefix.coef_, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(
                    intercept, prefix.intercept_, rtol=1e-12, atol=1e-13
                )
            if solver == "newton-cg":
                assert observer.cg_iterations == observer.hvp_count > 0
                assert observer.snapshots[-1]["hvp_count"] == observer.hvp_count
            print(
                classes,
                solver,
                "PASS",
                stock.n_iter_,
                observer.cg_iterations,
                observer.hvp_count,
            )
    print(
        "Observed endpoints, intermediate iterates, timestamps, counters and restoration passed."
    )


if __name__ == "__main__":
    main()
