"""Run matched sigmoid/arctan binary experiments. From root: python experiments/run_arctan.py"""

from pathlib import Path
import csv
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "implementations"))
from sigmoid import Newton_CG_Logistic_Regression, newton_cg_optimize
from arctan import NewtonCGArctanRegression
from run_standard import load_datasets, prepare

TABLES = ROOT / "results" / "tables"
PLOTS = ROOT / "results" / "plots"
LAM = 1.0
REPEATS = 5


def fit(model_class, X, y):
    model = model_class(y, X, LAM)
    started = time.perf_counter()
    w, info = newton_cg_optimize(
        model,
        np.zeros(X.shape[1]),
        maximum_outer_iterations=40,
        maximum_cg_iterations=100,
        cg_relative_tolerance=1e-3,
        gradient_relative_tolerance=1e-6,
        verbose=False,
    )
    elapsed = time.perf_counter() - started
    return model, w, info, elapsed


def calibration_plot(dataset, predictions):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="perfect")
    for name, (y, p) in predictions.items():
        centers, fractions, counts = [], [], []
        for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
            mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if mask.any():
                centers.append(float(p[mask].mean()))
                fractions.append(float(y[mask].mean()))
                counts.append(int(mask.sum()))
        ax.plot(centers, fractions, marker="o", label=name)
        with (TABLES / f"{dataset}_{name}_calibration.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["mean_probability", "positive_fraction", "count"])
            writer.writerows(zip(centers, fractions, counts))
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        title=f"{dataset}: test calibration",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"{dataset}_calibration.png", dpi=150)
    plt.close(fig)


def convergence_plots(dataset, histories):
    for key, xlabel, suffix in (
        ("outer", "Outer Newton iterations", "outer"),
        ("hvp_count", "Cumulative HVP evaluations", "hvp"),
        ("elapsed_seconds", "Wall-clock seconds", "time"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, history in histories.items():
            final = history[-1]["objective"]
            gap = [max(0.0, row["objective"] - final) for row in history]
            ax.semilogy(
                [row[key] for row in history],
                np.maximum(gap, 1e-12),
                marker="o",
                label=name,
            )
        ax.set(
            xlabel=xlabel,
            ylabel="Objective gap to own final value",
            title=f"{dataset}: binary convergence",
        )
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"{dataset}_activation_gap_vs_{suffix}.png", dpi=150)
        plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, X, y in load_datasets():
        if dataset not in ("digits_binary", "breast_cancer"):
            continue
        Xtr, Xte, ytr, yte = prepare(X, y)
        histories, predictions = {}, {}
        for name, cls in (
            ("sigmoid", Newton_CG_Logistic_Regression),
            ("arctan", NewtonCGArctanRegression),
        ):
            model, w, info, _ = fit(cls, Xtr, ytr)
            times = [fit(cls, Xtr, ytr)[3] for _ in range(REPEATS)]
            p = cls.sigmoid(Xte @ w) if name == "sigmoid" else cls.probability(Xte @ w)
            objective = model.objective(w)
            gradient_norm = float(np.linalg.norm(model.gradient_and_curvature(w)[0]))
            row = dict(
                dataset=dataset,
                activation=name,
                lambda_value=LAM,
                train_objective=objective,
                gradient_norm=gradient_norm,
                test_accuracy=float(accuracy_score(yte, p >= 0.5)),
                test_log_loss=float(log_loss(yte, np.column_stack((1 - p, p)))),
                brier_score=float(brier_score_loss(yte, p)),
                median_seconds=float(np.median(times)),
                all_seconds=";".join(f"{t:.6f}" for t in times),
                outer_iterations=info["history"][-1]["outer"],
                total_cg_iterations=info["total_cg_iterations"],
                hvp_count=info["counts"]["hvp"],
                objective_evals=info["counts"]["objective"],
                gradient_evals=info["counts"]["gradient"],
                termination_reason=info["termination_reason"],
            )
            rows.append(row)
            histories[name] = info["history"]
            predictions[name] = (yte, p)
            print(dataset, name, row)
        convergence_plots(dataset, histories)
        calibration_plot(dataset, predictions)
    with (TABLES / "activation_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
