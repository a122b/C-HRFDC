"""Classify one image with a calibrated C-HRFDC detector."""
import json
import math

import torch
from PIL import Image

from compute_detection_scores import detector_scores, load_bank


@torch.no_grad()
def detect(model, x, layer, bank, calibration, fpr):
    from build_feature_bank import extract_features, normalize_image

    if calibration["bank_id"] != bank["id"]:
        raise ValueError("Bank changed. Refit calibration before detection.")
    thresholds = calibration["thresholds"].get(str(float(fpr)))
    if thresholds is None:
        raise ValueError("Choose a calibrated target FPR")
    label = int(model(normalize_image(x)).argmax(1).item())
    if label not in bank["features"]:
        raise ValueError(f"Prediction {label} has no reference bank. Detection is undefined.")
    z = extract_features(model, x, layer)
    score, knn, mah = detector_scores(z, [label], bank, calibration["k"], calibration["stats"])
    score, threshold = score.item(), thresholds[str(label)]
    if not math.isfinite(score) or not math.isfinite(threshold):
        raise ValueError("Invalid score or threshold")
    return {"prediction": label, "knn": knn.item(), "mahalanobis": mah.item(),
            "score": score, "threshold": threshold, "accepted": score <= threshold,
            "decision": "adversarial" if score > threshold else "clean"}


def main():
    from build_feature_bank import get_input_transform, load_json, parser, setup

    p = parser()
    p.add_argument("--image", required=True)
    p.add_argument("--fpr", type=float, default=0.05)
    args = p.parse_args()
    cfg, device, model = setup(args)
    bank = load_bank(cfg, device)
    calibration = load_json(cfg["output"]["calibration"])
    if calibration["k"] != cfg["detector"]["k"]:
        raise ValueError("k changed. Refit calibration.")
    transform = get_input_transform(cfg["model"]["name"])
    with Image.open(args.image) as image:
        x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    result = detect(model, x, cfg["model"]["layer"], bank, calibration, args.fpr)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
