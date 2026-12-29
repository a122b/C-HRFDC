"""Build the C-HRFDC reference bank from correctly classified clean images."""
import argparse
import json
import sys
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import normalize
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.load_model import load_target_model


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/imagenet100_resnet34.yaml")
    p.add_argument("--batch_size", type=int, default=32)
    return p


def setup(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = load_target_model(cfg["model"]["name"], device)
    return cfg, device, model


def get_input_transform(model_name):
    model_name = model_name.lower()

    if model_name in ["inception_v3", "inceptionv3"]:
        return transforms.Compose(
            [
                transforms.Resize(342),
                transforms.CenterCrop(299),
                transforms.ToTensor(),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class CleanDataset(Dataset):
    def __init__(self, correct_clean_file, split="reference", model_name="resnet34"):
        self.data = load_json(correct_clean_file)
        self.classes = self.data["classes"]
        self.split = split

        self.items = []
        for class_id in self.classes:
            records = self.data["splits"][class_id][split]
            for rec in records:
                self.items.append(
                    {
                        "path": rec["path"],
                        "class_id": class_id,
                        "local_label": rec.get("local_label", None),
                        "imagenet1k_label": rec.get("imagenet1k_label", None),
                    }
                )

        self.transform = get_input_transform(model_name)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img = Image.open(item["path"]).convert("RGB")
        x = self.transform(img)

        return x, item["class_id"], item["path"]


def normalize_per_image(x):
    b = x.size(0)
    flat = x.view(b, -1)
    min_v = flat.min(dim=1)[0].view(b, 1, 1, 1)
    max_v = flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - min_v) / (max_v - min_v + 1e-6)


def normalize_image(x):
    return normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.no_grad()
def extract_features(model, x, layer):
    kernel = x.new_tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    residual = F.conv2d(x, kernel.repeat(3, 1, 1, 1), padding=1, groups=3).abs()
    pooled = []

    def capture(module, inputs, output):
        pooled.append(F.adaptive_avg_pool2d(output, 1).flatten(1))

    handle = model.get_submodule(layer).register_forward_hook(capture)
    try:
        model(normalize_image(normalize_per_image(residual)))
    finally:
        handle.remove()
    return pooled[0]


def batches(cfg, model, device, split, batch_size):
    data = CleanDataset(cfg["output"]["correct_clean_file"],
                                        split, cfg["model"]["name"])
    if data.data["meta"]["model"] != cfg["model"]["name"]:
        raise ValueError("Filtered data belongs to a different model")
    if not data.data["meta"].get("all_clean_calibration"):
        raise ValueError("Regenerate clean splits with filter_correct_clean.py")
    if split == "threshold":
        for images, _, _ in tqdm(DataLoader(data, batch_size=batch_size), desc=split):
            x = images.to(device)
            with torch.no_grad():
                predictions = model(normalize_image(x)).argmax(1).tolist()
            yield extract_features(model, x, cfg["model"]["layer"]), predictions
        return
    labels = {}
    for item in data.items:
        label = int(item["imagenet1k_label"])
        if labels.setdefault(item["class_id"], label) != label:
            raise ValueError("Inconsistent class mapping")
    if len(set(labels.values())) != len(labels):
        raise ValueError("Duplicate ImageNet labels. Check label_map.json")
    if split == "reference" and set(data.classes) != set(labels):
        raise ValueError("Missing reference samples for one or more classes")
    for images, classes, _ in tqdm(DataLoader(data, batch_size=batch_size), desc=split):
        z = extract_features(model, images.to(device), cfg["model"]["layer"])
        yield z, [labels[c] for c in classes]


def build_class_means(features_by_class):
    means = {}
    for class_id, feats in features_by_class.items():
        means[class_id] = feats.mean(dim=0)
    return means


def build_shared_precision(features_by_class, means):
    centered = []

    for class_id, feats in features_by_class.items():
        mu = means[class_id].view(1, -1)
        centered.append(feats - mu)

    centered = torch.cat(centered, dim=0)

    n, d = centered.shape
    if n - len(means) < d:
        raise ValueError("Too few independent reference samples for equation (4)")

    cov = centered.t().matmul(centered) / n
    if not torch.isfinite(cov).all() or torch.linalg.matrix_rank(cov, hermitian=True) < d:
        raise ValueError("Singular shared covariance. Check reference coverage and features.")
    return torch.linalg.inv(cov)


def main():
    args = parser().parse_args()
    cfg, device, model = setup(args)
    groups = {}
    for z, labels in batches(cfg, model, device, "reference", args.batch_size):
        for feature, label in zip(z.cpu(), labels):
            groups.setdefault(label, []).append(feature)
    refs = {label: torch.stack(items).double() for label, items in groups.items()}
    means = build_class_means(refs)
    precision = build_shared_precision(refs, means)
    path = Path(cfg["output"]["feature_bank"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "c-hrfdc-v2", "id": uuid.uuid4().hex, "model": cfg["model"], "features": refs,
                "means": means, "precision": precision}, path)
    print(path)


if __name__ == "__main__":
    main()
