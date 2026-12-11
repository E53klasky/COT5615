"""Additional final audit: python test/final_audit.py."""

from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from arctan import NewtonCGArctanRegression
from softmax import SoftmaxNewtonCG


def main():
    rng = np.random.default_rng(17)
    X = np.column_stack((np.ones(20), rng.normal(size=(20, 5))))
    rows = []
    for name, cls in [
        ("sigmoid", Newton_CG_Logistic_Regression),
        ("arctan", NewtonCGArctanRegression),
        ("softmax", SoftmaxNewtonCG),
    ]:
        multi = name == "softmax"
        y = rng.integers(0, 3 if multi else 2, len(X))
        model = cls(X, y, 3, 0.7) if multi else cls(y, X, 0.7)
        shape = (6, 3) if multi else (6,)
        project = model.project if multi else lambda a: a
        w, a, b = [project(rng.normal(size=shape)) for _ in range(3)]
        g, state = (
            model.gradient_and_probabilities(w)
            if multi
            else model.gradient_and_curvature(w)
        )
        ha, hb = [model.hessian_vector_product(v, state) for v in (a, b)]
        symmetry = abs(np.sum(a * hb) - np.sum(b * ha))
        quadratic = np.sum(a * ha)
        assert symmetry < 1e-10 and quadratic >= -1e-10
        gauge = 0.0
        if multi:
            original = rng.normal(size=shape)
            projected = model.project(original)
            assert np.allclose(
                model.probabilities(original), model.probabilities(projected)
            )
            assert np.linalg.norm(projected[1:]) <= np.linalg.norm(original[1:]) + 1e-12
            direction, _, _ = model.conjugate_gradient(
                lambda v: model.hessian_vector_product(v, state), -g, 100, 1e-3
            )
            gauge = max(np.max(np.abs(v.sum(axis=1))) for v in (w, g, ha, direction))
        # Wrap actual methods: assert all calls are included in optimizer counters.
        calls = dict(objective=0, gradient=0, hvp=0)
        objectives = []
        for key, method in [
            ("objective", "objective"),
            (
                "gradient",
                "gradient_and_probabilities" if multi else "gradient_and_curvature",
            ),
            ("hvp", "hessian_vector_product"),
        ]:
            original = getattr(model, method)

            def wrapper(*args, _key=key, _original=original):
                nonlocal gauge
                calls[_key] += 1
                if multi and _key in ("objective", "gradient"):
                    gauge = max(gauge, float(np.max(np.abs(args[0].sum(axis=1)))))
                result = _original(*args)
                if _key == "objective":
                    objectives.append(float(result))
                return result

            setattr(model, method, wrapper)
        result, info = (
            model.optimize(W_initial=w)
            if multi
            else newton_cg_optimize(model, w, verbose=False)
        )
        assert info["counts"] == calls
        assert info["total_cg_iterations"] == calls["hvp"]
        history = info["history"]
        assert all(r["objective"] in objectives for r in history)
        assert all(
            history[i + 1]["objective"] <= history[i]["objective"] + 1e-10
            for i in range(len(history) - 1)
        )
        assert all(
            history[i + 1]["elapsed_seconds"] >= history[i]["elapsed_seconds"]
            for i in range(len(history) - 1)
        )
        assert gauge < 1e-10
        rows.append(
            dict(
                model=name,
                symmetry_absolute_error=symmetry,
                symmetry_relative_error=symmetry
                / max(1, abs(np.sum(a * hb)), abs(np.sum(b * ha))),
                quadratic_form=quadratic,
                max_gauge_residual=gauge,
                counters_pass=True,
                history_pass=True,
            )
        )
    # Curvature aborts are counted as attempted CG iterations, including the HVP.
    for action in (lambda v: -v, lambda v: np.full_like(v, np.nan)):
        _, info = Newton_CG_Logistic_Regression.conjugate_gradient(
            action, np.ones(3), 100
        )
        assert info["iterations"] == 1 and not info["positive_curvature"]
        _, steps, ok = SoftmaxNewtonCG.conjugate_gradient(
            action, np.ones((2, 3)), 100, 1e-3
        )
        assert steps == 1 and not ok
    # The arctan scalar operations must not overflow by squaring finite scores.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scores = np.array([-1e200, 0.0, 1e200])
        assert np.all(np.isfinite(NewtonCGArctanRegression.phi_star(scores)))
        for label in (0, 1):
            model = NewtonCGArctanRegression(
                np.array([label]), np.array([[1.0, 1.0]]), 0.0
            )
            for score in (-1e200, 1e200):
                w = np.array([score, 0.0])
                assert np.isfinite(model.objective(w))
                g, c = model.gradient_and_curvature(w)
                assert np.all(np.isfinite(g)) and np.all(np.isfinite(c))
    path = ROOT / "results/tables/final_audit.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print("Additional audit passed.")


if __name__ == "__main__":
    main()
