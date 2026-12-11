"""Standard sigmoid / softmax Newton–CG experiments.

Outputs (from repository root):
  results/tables/summary.csv
  results/plots/<dataset>_objective_vs_{outer,hvp,time}.png

Run:
  python download_datasets.py
  python experiments/run_standard.py
"""

from __future__ import annotations

from pathlib import Path
import csv
import sys
import time
from contextlib import nullcontext
from sklearn_observer import Observer

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from softmax import SoftmaxNewtonCG

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
PLOTS = RESULTS / "plots"
REPEATS = 5
LAM = 1.0
DATASET_NAMES = (
    "digits_binary",
    "breast_cancer",
    "digits_multiclass",
    "wine",
)


def load_datasets():
    root = ROOT / "datasets"
    for name in DATASET_NAMES:
        path = root / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; run python download_datasets.py"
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


def dataset_information():
    """Save split counts, dimensions, and training-only scaling checks."""
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, X, y in load_datasets():
        Xtr, Xte, ytr, yte = prepare(X, y)
        # An independent fit on the training partition verifies the transform.
        raw_train, raw_test, _, _ = train_test_split(
            X, y, test_size=0.25, random_state=7, stratify=y
        )
        scaler = StandardScaler().fit(raw_train)
        assert np.allclose(Xtr[:, 1:], scaler.transform(raw_train))
        assert np.allclose(Xte[:, 1:], scaler.transform(raw_test))
        for split, labels in (("train", ytr), ("test", yte)):
            for cls, count in zip(*np.unique(labels, return_counts=True)):
                rows.append(
                    dict(
                        dataset=name,
                        split=split,
                        sample_count=len(labels),
                        class_label=int(cls),
                        class_count=int(count),
                        original_features=X.shape[1],
                        augmented_features=Xtr.shape[1],
                        scaling_fit="training_only",
                    )
                )
    path = TABLES / "dataset_information.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def fit_student(X_train, y_train, lam, binary, verbose=False):
    if binary:
        model = Newton_CG_Logistic_Regression(y_train, X_train, lam)
        start = time.perf_counter()
        w, info = newton_cg_optimize(model, np.zeros(X_train.shape[1]), verbose=verbose)
        elapsed = time.perf_counter() - start
    else:
        model = SoftmaxNewtonCG(X_train, y_train, len(np.unique(y_train)), lam)
        start = time.perf_counter()
        w, info = model.optimize(verbose=verbose)
        elapsed = time.perf_counter() - start
    return model, w, info, elapsed


def student_metrics(model, w, X_test, y_test, binary):
    objective = model.objective(w)
    if binary:
        gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(w)[0]))
        probabilities = model.sigmoid(X_test @ w)
    else:
        gradient_norm = float(np.linalg.norm(model.gradient_and_probabilities(w)[0]))
        scores = X_test @ w
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    accuracy = float(
        accuracy_score(
            y_test, probabilities >= 0.5 if binary else probabilities.argmax(axis=1)
        )
    )
    brier = float(brier_score_loss(y_test, probabilities)) if binary else ""
    return (
        objective,
        gradient_norm,
        float(log_loss(y_test, probabilities)),
        accuracy,
        brier,
    )


def fit_sklearn(
    X_train, y_train, X_test, y_test, model, binary, lam, solver, observe=False
):
    baseline = LogisticRegression(
        C=1 / lam,
        solver=solver,
        fit_intercept=True,
        max_iter=20000 if solver == "sag" else 2000,
        tol=1e-7,
        random_state=7,
    )
    observer = Observer(solver) if observe else None
    with observer.installed() if observe else nullcontext():
        start = time.perf_counter()
        baseline.fit(X_train[:, 1:], y_train)
        elapsed = time.perf_counter() - start
    history = []
    if observer:
        for snap in observer.snapshots:
            if solver == "sag":
                weights = np.vstack((snap["intercept"], snap["coef"]))
                if binary:
                    weights = weights[:, 0]
            elif binary:
                weights = np.r_[snap["coef"][-1], snap["coef"][:-1]]
            else:
                coefficients = snap["coef"].reshape(
                    (len(baseline.classes_), -1), order="F"
                )
                weights = np.vstack((coefficients[:, -1], coefficients[:, :-1].T))
            objective = model.objective(weights)
            gradient = (
                model.gradient_and_curvature(weights)[0]
                if binary
                else model.gradient_and_probabilities(weights)[0]
            )
            history.append(
                dict(
                    outer=snap["iteration"],
                    objective=objective,
                    gradient_norm=float(np.linalg.norm(gradient)),
                    hvp_count=snap["hvp_count"],
                    cg_iterations=snap["cg_iterations"],
                    elapsed_seconds=snap["elapsed_seconds"],
                )
            )
        assert history[-1]["outer"] == int(baseline.n_iter_[0])
        if solver == "newton-cg":
            assert observer.cg_iterations == observer.hvp_count

    if binary:
        bw = np.r_[baseline.intercept_[0], baseline.coef_[0]]
        objective = model.objective(bw)
        gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(bw)[0]))
    else:
        bw = np.vstack((baseline.intercept_, baseline.coef_.T))
        objective = model.objective(bw)
        gradient_norm = float(np.linalg.norm(model.gradient_and_probabilities(bw)[0]))

    pred = baseline.predict_proba(X_test[:, 1:])
    return {
        "method": f"sklearn_{solver}",
        "objective": objective,
        "gradient_norm": gradient_norm,
        "test_log_loss": float(log_loss(y_test, pred)),
        "test_accuracy": float(accuracy_score(y_test, baseline.predict(X_test[:, 1:]))),
        "brier_score": float(brier_score_loss(y_test, pred[:, 1])) if binary else "",
        "seconds": elapsed,
        "solver_iterations": int(baseline.n_iter_[0]),
        "iteration_unit": "epochs" if solver == "sag" else "outer_newton_iterations",
        "outer_iterations": "" if solver == "sag" else int(baseline.n_iter_[0]),
        "total_cg_iterations": (
            observer.cg_iterations if observe and solver == "newton-cg" else "N/A"
        ),
        "hvp_count": observer.hvp_count if observe and solver == "newton-cg" else "N/A",
        "objective_evals": (
            observer.objective_evals
            if observe and solver == "newton-cg"
            else "unavailable"
        ),
        "gradient_evals": (
            observer.gradient_evals
            if observe and solver == "newton-cg"
            else "unavailable"
        ),
        "history": history,
        "coefficients": np.r_[baseline.coef_.ravel(), baseline.intercept_],
    }


def save_history(dataset, method, history):
    path = TABLES / f"{dataset}_{method}_history.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def median_time(times):
    return float(np.median(times))


def save_plots(dataset, history, sklearn_markers):
    """Write three PNGs under results/plots/."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    outers = [row["outer"] for row in history]
    objectives = [row["objective"] for row in history]
    hvps = [row["hvp_count"] for row in history]
    times = [row["elapsed_seconds"] for row in history]

    specs = [
        (
            "outer",
            outers,
            "Outer Newton iteration",
            f"{dataset}_objective_vs_outer.png",
        ),
        (
            "hvp",
            hvps,
            "Cumulative Hessian–vector products",
            f"{dataset}_objective_vs_hvp.png",
        ),
        (
            "time",
            times,
            "Wall-clock time (seconds)",
            f"{dataset}_objective_vs_time.png",
        ),
    ]

    written = []
    for kind, xs, xlabel, filename in specs:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.plot(xs, objectives, marker="o", label="our team's Newton–CG")
        for marker in sklearn_markers:
            if kind == "hvp" and marker["method"] == "sklearn_sag":
                continue
            key = {"outer": "outer", "hvp": "hvp_count", "time": "elapsed_seconds"}[
                kind
            ]
            curve = marker["history"]
            ax.plot(
                [r[key] for r in curve],
                [r["objective"] for r in curve],
                label=marker["method"],
            )
        if kind == "outer":
            xlabel = "Newton outer iterations / SAG epochs"
        if kind == "time":
            xlabel = "Observed fit wall-clock seconds (includes observation overhead)"
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Training objective")
        ax.set_title(f"{dataset}: objective convergence")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = PLOTS / filename
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def run_experiment(lam=LAM, repeats=REPEATS):
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    dataset_information()

    rows = []
    all_plot_paths = []

    print(f"Results directory: {RESULTS}")
    print(f"Tables: {TABLES}")
    print(f"Plots:  {PLOTS}")
    print(f"Timing repeats R={repeats}; reporting median wall-clock seconds.")
    print("Regularization: student lambda={0}; sklearn C=1/lambda.\n".format(lam))

    for name, X, y in load_datasets():
        X_train, X_test, y_train, y_test = prepare(X, y)
        classes, counts = np.unique(y_train, return_counts=True)
        binary = len(classes) == 2
        print(
            f"=== {name} ===\n"
            f"  features={X_train.shape[1] - 1}, train={len(y_train)}, "
            f"test={len(y_test)}, class_counts={dict(zip(classes.tolist(), counts.tolist()))}"
        )

        # Canonical student run (for metrics + convergence history / plots).
        model, w, info, _ = fit_student(X_train, y_train, lam, binary, verbose=False)
        objective, gradient_norm, test_ll, test_accuracy, brier = student_metrics(
            model, w, X_test, y_test, binary
        )
        history = info["history"]
        save_history(name, "student_newton_cg", history)

        student_times = []
        for _ in range(repeats):
            _, _, _, elapsed = fit_student(X_train, y_train, lam, binary, verbose=False)
            student_times.append(elapsed)
        student_median = median_time(student_times)

        student_row = {
            "dataset": name,
            "method": "student_newton_cg",
            "n_features": X_train.shape[1] - 1,
            "n_train": len(y_train),
            "n_classes": len(classes),
            "objective": objective,
            "gradient_norm": gradient_norm,
            "test_log_loss": test_ll,
            "test_accuracy": test_accuracy,
            "brier_score": brier,
            "median_seconds": student_median,
            "all_seconds": ";".join(f"{t:.6f}" for t in student_times),
            "outer_iterations": history[-1]["outer"],
            "solver_iterations": history[-1]["outer"],
            "iteration_unit": "outer_newton_iterations",
            "total_cg_iterations": info["total_cg_iterations"],
            "hvp_count": info["counts"]["hvp"],
            "objective_evals": info["counts"]["objective"],
            "gradient_evals": info["counts"]["gradient"],
            "termination_reason": info["termination_reason"],
        }
        rows.append(student_row)
        print(
            f"  student Newton-CG: objective={objective:.6g}, "
            f"|g|={gradient_norm:.3g}, test log_loss={test_ll:.6g}, "
            f"median_s={student_median:.4f}, outer={student_row['outer_iterations']}, "
            f"CG={student_row['total_cg_iterations']}, HVP={student_row['hvp_count']}"
        )

        sklearn_markers = []
        for solver in ("sag", "newton-cg"):
            observed = fit_sklearn(
                X_train,
                y_train,
                X_test,
                y_test,
                model,
                binary,
                lam,
                solver,
                observe=True,
            )
            save_history(name, observed["method"], observed["history"])
            timed = []
            last = None
            for _ in range(repeats):
                last = fit_sklearn(
                    X_train, y_train, X_test, y_test, model, binary, lam, solver
                )
                timed.append(last["seconds"])
            np.testing.assert_allclose(
                observed["coefficients"], last["coefficients"], rtol=1e-10, atol=1e-11
            )
            assert observed["solver_iterations"] == last["solver_iterations"]
            med = median_time(timed)
            row = {
                "dataset": name,
                "method": last["method"],
                "n_features": X_train.shape[1] - 1,
                "n_train": len(y_train),
                "n_classes": len(classes),
                "objective": last["objective"],
                "gradient_norm": last["gradient_norm"],
                "test_log_loss": last["test_log_loss"],
                "test_accuracy": last["test_accuracy"],
                "brier_score": last["brier_score"],
                "median_seconds": med,
                "all_seconds": ";".join(f"{t:.6f}" for t in timed),
                "outer_iterations": last["outer_iterations"],
                "solver_iterations": last["solver_iterations"],
                "iteration_unit": last["iteration_unit"],
                "total_cg_iterations": observed["total_cg_iterations"],
                "hvp_count": observed["hvp_count"],
                "objective_evals": observed["objective_evals"],
                "gradient_evals": observed["gradient_evals"],
                "termination_reason": "not_exposed_by_sklearn",
            }
            rows.append(row)
            sklearn_markers.append(
                {
                    "method": last["method"],
                    "objective": last["objective"],
                    "median_seconds": med,
                    "history": observed["history"],
                }
            )
            print(
                f"  {last['method']}: objective={last['objective']:.6g}, "
                f"|g|={last['gradient_norm']:.3g}, "
                f"test log_loss={last['test_log_loss']:.6g}, "
                f"median_s={med:.4f}, iters={last['solver_iterations']}"
            )

        plot_paths = save_plots(name, history, sklearn_markers)
        all_plot_paths.extend(plot_paths)
        for path in plot_paths:
            print(f"  wrote {path.relative_to(ROOT)}")
        print()

    fieldnames = [
        "dataset",
        "method",
        "n_features",
        "n_train",
        "n_classes",
        "objective",
        "gradient_norm",
        "test_log_loss",
        "test_accuracy",
        "brier_score",
        "median_seconds",
        "all_seconds",
        "outer_iterations",
        "solver_iterations",
        "iteration_unit",
        "total_cg_iterations",
        "hvp_count",
        "objective_evals",
        "gradient_evals",
        "termination_reason",
    ]
    summary_path = TABLES / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Summary table: {summary_path.relative_to(ROOT)}")
    print(f"Wrote {len(all_plot_paths)} plots under {PLOTS.relative_to(ROOT)}/")
    return summary_path, all_plot_paths


if __name__ == "__main__":
    run_experiment()
