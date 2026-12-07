from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_digits,
    load_breast_cancer,
    load_wine,
)

output_dir = Path(__file__).resolve().parent / "datasets"
output_dir.mkdir(exist_ok=True)

datasets = {
    "digits_binary": load_digits(n_class=2),
    "digits_multiclass": load_digits(),
    "breast_cancer": load_breast_cancer(),
    "wine": load_wine(),
}

for name, dataset in datasets.items():
    X = dataset.data
    y = dataset.target

    df = pd.DataFrame(X, columns=dataset.feature_names)
    df["target"] = y

    path = output_dir / f"{name}.csv"
    df.to_csv(path, index=False)

    classes, counts = np.unique(y, return_counts=True)

    print(f"\nDataset: {name}")
    print(f"  Samples:  {X.shape[0]}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes:  {len(classes)}")
    print(f"  Class counts: {dict(zip(classes.tolist(), counts.tolist()))}")
    print(f"  Saved to: {path}")

print("\nAll datasets saved successfully.")
