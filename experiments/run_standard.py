"""Standard sigmoid / softmax (plus binary arctan) Newton–CG experiments.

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

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from softmax import SoftmaxNewtonCG
from arctan import Newton_CG_Atan_Classifier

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


def fit_student(X_train, y_train, lam, binary, verbose=False):
    if binary:
        model = Newton_CG_Logistic_Regression(y_train, X_train, lam)
        start = time.perf_counter()
        w, info = newton_cg_optimize(
            model, np.zeros(X_train.shape[1]), verbose=verbose
        )
        elapsed = time.perf_counter() - start
    else:
        model = SoftmaxNewtonCG(X_train, y_train, len(np.unique(y_train)), lam)
        start = time.perf_counter()
        w, info = model.optimize(verbose=verbose)
        elapsed = time.perf_counter() - start
    return model, w, info, elapsed

def fit_student_atan(X_train, y_train, lam, verbose=False):
    model = Newton_CG_Atan_Classifier(y_train, X_train, lam)
    start = time.perf_counter()
    w, info = newton_cg_optimize(
        model, np.zeros(X_train.shape[1]), verbose=verbose
    )
    elapsed = time.perf_counter() - start
    return model, w, info, elapsed


def student_metrics(model, w, X_test, y_test, binary):
    objective = model.objective(w)
    if binary:
        gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(w)[0]))
        probabilities = model.sigmoid(X_test @ w)
    else:
        gradient_norm = float(
            np.linalg.norm(model.gradient_and_probabilities(w)[0])
        )
        scores = X_test @ w
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    return objective, gradient_norm, float(log_loss(y_test, probabilities))

def atan_metrics(model, w):
    objective = float(model.objective(w))
    gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(w)[0]))
    return objective, gradient_norm


def fit_sklearn(X_train, y_train, X_test, y_test, model, binary, lam, solver):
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
        objective = model.objective(bw)
        gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(bw)[0]))
    else:
        bw = np.vstack((baseline.intercept_, baseline.coef_.T))
        objective = model.objective(bw)
        gradient_norm = float(
            np.linalg.norm(model.gradient_and_probabilities(bw)[0])
        )

    return {
        "method": f"sklearn_{solver}",
        "objective": objective,
        "gradient_norm": gradient_norm,
        "test_log_loss": float(log_loss(y_test, baseline.predict_proba(X_test[:, 1:]))),
        "seconds": elapsed,
        "outer_iterations": int(baseline.n_iter_[0]),
        "total_cg_iterations": "",
        "hvp_count": "",
        "objective_evals": "",
        "gradient_evals": "",
    }


def median_time(times):
    return float(np.median(times))


def save_plots(dataset, history, sklearn_markers, atan_history=None):
    """Write three PNGs under results/plots/."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    outers = [row["outer"] for row in history]
    objectives = [row["objective"] for row in history]
    hvps = [row["hvp_count"] for row in history]
    times = [row["elapsed_seconds"] for row in history]

    specs = [
        ("outer", outers, "Outer Newton iteration", f"{dataset}_objective_vs_outer.png"),
        ("hvp", hvps, "Cumulative Hessian–vector products", f"{dataset}_objective_vs_hvp.png"),
        ("time", times, "Wall-clock time (seconds)", f"{dataset}_objective_vs_time.png"),
    ]

    written = []
    for kind, xs, xlabel, filename in specs:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.plot(xs, objectives, marker="o", label="our team's Newton–CG")
        if atan_history is not None:
            atan_xs = {
                "outer": [row["outer"] for row in atan_history],
                "hvp": [row["hvp_count"] for row in atan_history],
                "time": [row["elapsed_seconds"] for row in atan_history],
            }[kind]
            atan_objs = [row["objective"] for row in atan_history]
            ax.plot(atan_xs, atan_objs, marker="d", linestyle="--", label="our team's Newton–CG (atan)")
        if kind == "time":
            for marker in sklearn_markers:
                ax.scatter(
                    [marker["median_seconds"]],
                    [marker["objective"]],
                    marker="s" if "sag" in marker["method"] else "^",
                    s=70,
                    label=(
                        f"{marker['method']} "
                        f"(median {marker['median_seconds']:.3f}s)"
                    ),
                )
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
        model, w, info, _ = fit_student(
            X_train, y_train, lam, binary, verbose=False
        )
        objective, gradient_norm, test_ll = student_metrics(
            model, w, X_test, y_test, binary
        )
        history = info["history"]

        student_times = []
        for _ in range(repeats):
            _, _, _, elapsed = fit_student(
                X_train, y_train, lam, binary, verbose=False
            )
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
            "median_seconds": student_median,
            "all_seconds": ";".join(f"{t:.6f}" for t in student_times),
            "outer_iterations": history[-1]["outer"],
            "total_cg_iterations": info["total_cg_iterations"],
            "hvp_count": info["counts"]["hvp"],
            "objective_evals": info["counts"]["objective"],
            "gradient_evals": info["counts"]["gradient"],
        }
        rows.append(student_row)
        print(
            f"  student Newton-CG: objective={objective:.6g}, "
            f"|g|={gradient_norm:.3g}, test log_loss={test_ll:.6g}, "
            f"median_s={student_median:.4f}, outer={student_row['outer_iterations']}, "
            f"CG={student_row['total_cg_iterations']}, HVP={student_row['hvp_count']}"
        )

        atan_history = None
        if binary:
            atan_model, atan_w, atan_info, _ = fit_student_atan(
                X_train, y_train, lam, verbose=False
            )
            atan_obj, atan_grad_norm = atan_metrics(atan_model, atan_w)
            atan_history = atan_info["history"]

            atan_times = []
            for _ in range(repeats):
                _, _, _, elapsed = fit_student_atan(
                    X_train, y_train, lam, verbose=False
                )
                atan_times.append(elapsed)
            atan_median = median_time(atan_times)

            atan_row = {
                "dataset": name,
                "method": "student_atan_newton_cg",
                "n_features": X_train.shape[1] - 1,
                "n_train": len(y_train),
                "n_classes": len(classes),
                "objective": atan_obj,
                "gradient_norm": atan_grad_norm,
                "test_log_loss": "",
                "median_seconds": atan_median,
                "all_seconds": ";".join(f"{t:.6f}" for t in atan_times),
                "outer_iterations": atan_history[-1]["outer"],
                "total_cg_iterations": atan_info["total_cg_iterations"],
                "hvp_count": atan_info["counts"]["hvp"],
                "objective_evals": atan_info["counts"]["objective"],
                "gradient_evals": atan_info["counts"]["gradient"],
            }
            rows.append(atan_row)
            print(
                f"  student atan Newton-CG: objective={atan_obj:.6g}, "
                f"|g|={atan_grad_norm:.3g}, "
                f"median_s={atan_median:.4f}, outer={atan_row['outer_iterations']}, "
                f"CG={atan_row['total_cg_iterations']}, HVP={atan_row['hvp_count']}"
            )

        sklearn_markers = []
        for solver in ("sag", "newton-cg"):
            timed = []
            last = None
            for _ in range(repeats):
                last = fit_sklearn(
                    X_train, y_train, X_test, y_test, model, binary, lam, solver
                )
                timed.append(last["seconds"])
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
                "median_seconds": med,
                "all_seconds": ";".join(f"{t:.6f}" for t in timed),
                "outer_iterations": last["outer_iterations"],
                "total_cg_iterations": "",
                "hvp_count": "",
                "objective_evals": "",
                "gradient_evals": "",
            }
            rows.append(row)
            sklearn_markers.append(
                {
                    "method": last["method"],
                    "objective": last["objective"],
                    "median_seconds": med,
                }
            )
            print(
                f"  {last['method']}: objective={last['objective']:.6g}, "
                f"|g|={last['gradient_norm']:.3g}, "
                f"test log_loss={last['test_log_loss']:.6g}, "
                f"median_s={med:.4f}, iters={last['outer_iterations']}"
            )

        plot_paths = save_plots(name, history, sklearn_markers, atan_history=atan_history)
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
        "median_seconds",
        "all_seconds",
        "outer_iterations",
        "total_cg_iterations",
        "hvp_count",
        "objective_evals",
        "gradient_evals",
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
