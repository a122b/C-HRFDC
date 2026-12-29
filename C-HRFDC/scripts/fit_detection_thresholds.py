"""Fit score normalization and predicted-class thresholds on clean calibration data."""
import json
from pathlib import Path

import numpy as np

from compute_detection_scores import load_bank, raw_components, standardize_scores


def fit_standardization_and_thresholds(knn, mah, labels, classes, fprs):
    a, b = np.asarray(knn, dtype=float), np.asarray(mah, dtype=float)
    labels = np.asarray(labels)
    if not a.size or a.shape != b.shape or a.shape != labels.shape:
        raise ValueError("Expected matching nonempty calibration arrays")
    if not np.isfinite([a, b]).all() or min(a.std(), b.std()) == 0:
        raise ValueError("Nonfinite or constant calibration scores")
    stats = {"knn_mean": float(a.mean()), "knn_std": float(a.std()),
             "mah_mean": float(b.mean()), "mah_std": float(b.std())}
    fused = standardize_scores(a, b, stats)
    counts = {str(c): int((labels == c).sum()) for c in classes}
    missing = [c for c, n in counts.items() if n == 0]
    if missing:
        raise ValueError(f"No predicted calibration samples for classes {missing}")
    thresholds = {}
    for fpr in fprs:
        if not 0 < fpr < 1:
            raise ValueError("Invalid target FPR")
        thresholds[str(float(fpr))] = {
            str(c): float(np.quantile(fused[labels == c],
                                      1 - fpr)) for c in classes
        }
    return {"stats": stats, "thresholds": thresholds, "counts": counts}


def main():
    from build_feature_bank import batches, parser, setup

    p = parser()
    p.add_argument("--skip-unrepresented", action="store_true",
                   help="Exclude predictions without reference features and report the count")
    args = p.parse_args()
    cfg, device, model = setup(args)
    bank = load_bank(cfg, device)
    settings = cfg["detector"]
    knn, mah, labels = [], [], []
    excluded = 0
    for z, batch in batches(cfg, model, device, "threshold", args.batch_size):
        keep = [i for i, label in enumerate(batch) if label in bank["features"]]
        if len(keep) != len(batch):
            if not args.skip_unrepresented:
                raise ValueError("Undefined score for prediction outside bank. "
                                 "Check coverage or explicitly use --skip-unrepresented.")
            excluded += len(batch) - len(keep)
            if not keep:
                continue
            z, batch = z[keep], [batch[i] for i in keep]
        a, b = raw_components(z, batch, bank, settings["k"])
        knn.extend(a.tolist())
        mah.extend(b.tolist())
        labels.extend(batch)
    result = fit_standardization_and_thresholds(
        knn, mah, labels, bank["features"], settings["target_fprs"])
    result.update(excluded=excluded, bank_id=bank["id"], k=settings["k"])
    path = Path(cfg["output"]["calibration"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(path, "Calibrated:", len(labels), "Excluded:", excluded)


if __name__ == "__main__":
    main()
