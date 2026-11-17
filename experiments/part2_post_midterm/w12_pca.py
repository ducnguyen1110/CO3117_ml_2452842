import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.from_scratch.pca import fit_pca, inverse_transform, transform


def main():
    train_dir = ROOT / "data" / "UCI HAR Dataset" / "train"
    X = np.loadtxt(train_dir / "X_train.txt")
    subjects = np.loadtxt(train_dir / "subject_train.txt", dtype=int)
    if X.shape != (7352, 561) or subjects.shape != (7352,):
        raise ValueError("Expected the original UCI HAR training partition.")
    if not np.isfinite(X).all() or len(np.unique(subjects)) != 21:
        raise ValueError("Invalid features or unexpected subject count.")

    start = perf_counter()
    mean, components, ev = fit_pca(X, X.shape[1])
    fit_seconds = perf_counter() - start
    total_variance = X.var(axis=0, ddof=1).sum()
    results = {
        "dataset": "UCI HAR v1.0",
        "partition": "original training split; test data not loaded",
        "shape": list(X.shape),
        "subjects": np.unique(subjects).tolist(),
        "preprocessing": "training-mean centering only; no variance scaling",
        "evaluation": "in-sample reconstruction; no classification evaluation",
        "numpy_version": np.__version__,
        "fit_seconds": fit_seconds,
        "total_sample_variance": float(total_variance),
        "runs": [],
    }
    for k in (10, 30, 50, 100, 561):
        W = components[:k]
        Z = transform(X, mean, W)
        X_hat = inverse_transform(Z, mean, W)
        sse = float(np.sum((X - X_hat) ** 2))
        expected_sse = float((len(X) - 1) * ev[k:].sum())
        covariance = np.atleast_2d(np.cov(Z, rowvar=False))
        if not np.allclose(W @ W.T, np.eye(k), atol=1e-8):
            raise AssertionError("Components are not orthonormal.")
        if not np.allclose(covariance, np.diag(ev[:k]), atol=1e-8):
            raise AssertionError("Projection covariance does not match variances.")
        if not np.isclose(sse, expected_sse, rtol=1e-7, atol=1e-8):
            raise AssertionError("Reconstruction error does not match discarded variance.")
        row = {
            "k": k,
            "retained_variance_ratio": float(ev[:k].sum() / total_variance),
            "reconstruction_sse": sse,
            "reconstruction_mse_per_entry": sse / X.size,
            "expected_sse_from_discarded_variance": expected_sse,
        }
        results["runs"].append(row)
        print(f"k={k:3d} retained={row['retained_variance_ratio']:.6%} "
              f"MSE={row['reconstruction_mse_per_entry']:.8f} SSE={sse:.6f}")

    output = ROOT / "results" / "w12_pca.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
