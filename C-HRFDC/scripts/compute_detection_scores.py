"""C-HRFDC distances and standardized fusion (equations 5-8)."""
import torch


def load_bank(cfg, device):
    bank = torch.load(cfg["output"]["feature_bank"], map_location=device, weights_only=True)
    if bank.get("format") != "c-hrfdc-v2":
        raise ValueError("Rebuild the bank using unnormalized pooled features")
    if bank["model"] != cfg["model"]:
        raise ValueError("Feature bank model or layer mismatch")
    return bank


def raw_components(features, labels, bank, k):
    """Bank keys are predicted ImageNet-1K labels, including for filtered clean data."""
    if k < 1 or len(features) != len(labels):
        raise ValueError("Expected positive k and one label per feature")
    knns, mahs = [], []
    for feature, label in zip(features, labels):
        label = int(label)
        refs = bank["features"][label]
        kk = min(k, refs.size(0))
        if not kk:
            raise ValueError(f"Empty reference bank for {label}")
        z = feature.to(refs).unsqueeze(0)
        dist2 = (refs - z).square().sum(dim=1)
        knns.append(dist2.topk(kk, largest=False).values.mean())
        diff = z - bank["means"][label]
        quad = torch.einsum("bi,ij,bj->b", diff, bank["precision"], diff)
        mahs.append(torch.sqrt(quad.clamp_min(0)))
    return torch.stack(knns), torch.cat(mahs)


def standardize_scores(knn, mah, stats):
    return ((knn - stats["knn_mean"]) / stats["knn_std"]
            + (mah - stats["mah_mean"]) / stats["mah_std"])


def detector_scores(features, labels, bank, k, stats):
    knn, mah = raw_components(features, labels, bank, k)
    return standardize_scores(knn.double(), mah.double(), stats), knn, mah
