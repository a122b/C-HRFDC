import argparse
import json
import re
from pathlib import Path
from difflib import get_close_matches

import yaml
from PIL import Image
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.load_model import load_target_model


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def normalize_name(s: str) -> str:
    s = s.lower()
    s = s.replace("_", " ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = " ".join(s.split())
    return s


def unwrap_logits(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "logits"):
        return output.logits
    return output


def build_local_to_imagenet1k_mapping(label_map, categories):
    """
    ImageNet-100 的标签是 0-99。
    预训练模型输出是 ImageNet-1K 的 0-999。
    这里把 local label 映射到 ImageNet-1K label。
    """
    category_lookup = {}

    for idx, cat_name in enumerate(categories):
        candidates = [cat_name]
        candidates += [x.strip() for x in cat_name.split(",")]

        for c in candidates:
            key = normalize_name(c)
            if key and key not in category_lookup:
                category_lookup[key] = idx

    local_to_1k = {}
    unmatched = {}

    all_keys = list(category_lookup.keys())

    for local_label_str, item in label_map.items():
        class_name = item["class_name"] if isinstance(item, dict) else str(item)

        candidates = [class_name]
        candidates += [x.strip() for x in class_name.split(",")]

        found = None

        for c in candidates:
            key = normalize_name(c)
            if key in category_lookup:
                found = category_lookup[key]
                break

        if found is None:
            key = normalize_name(class_name)
            close = get_close_matches(key, all_keys, n=1, cutoff=0.92)
            if close:
                found = category_lookup[close[0]]

        if found is None:
            unmatched[local_label_str] = class_name
        else:
            local_to_1k[local_label_str] = found

    if unmatched:
        print("\n[ERROR] Some local labels cannot be mapped to ImageNet-1K labels:")
        for k, v in unmatched.items():
            print(f"  local label {k}: {v}")
        print("\nYou need to manually fix these labels before filtering.")
        raise RuntimeError("Local label to ImageNet-1K mapping failed.")

    return local_to_1k


def get_local_label_from_class_id(class_id: str) -> int:
    """
    ImageNet-100 class directory examples:
    000_xxx
    001_xxx
    ...
    所以前面的数字就是 local label。
    """
    m = re.match(r"^(\d+)", class_id)
    if m is None:
        raise ValueError(
            f"Cannot parse local label from class_id: {class_id}. "
            "Expected folder name like 000_class_name."
        )
    return int(m.group(1))


class PathImageDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        img = self.transform(img)

        target_1k = int(rec["imagenet1k_label"])

        return img, target_1k, idx


def build_records_for_split(split_data, split_name, local_to_1k):
    records = []

    for class_id in split_data["classes"]:
        local_label = get_local_label_from_class_id(class_id)
        imagenet1k_label = int(local_to_1k[str(local_label)])

        paths = split_data["splits"][class_id][split_name]

        for p in paths:
            records.append(
                {
                    "path": p,
                    "class_id": class_id,
                    "local_label": local_label,
                    "imagenet1k_label": imagenet1k_label,
                    "split": split_name,
                }
            )

    return records


@torch.no_grad()
def filter_one_split(model, dataloader, records, device):
    kept = []
    total = 0
    correct = 0

    for images, targets, indices in tqdm(dataloader, desc="Filtering"):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        logits = unwrap_logits(logits)

        probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)

        is_correct = preds.eq(targets)

        for i in range(images.size(0)):
            total += 1

            rec = records[int(indices[i])]
            pred = int(preds[i].cpu())
            target = int(targets[i].cpu())
            conf = float(confs[i].cpu())

            if bool(is_correct[i].cpu()):
                correct += 1
                new_rec = dict(rec)
                new_rec["pred"] = pred
                new_rec["confidence"] = conf
                kept.append(new_rec)

    acc = correct / total if total > 0 else 0.0

    return kept, {"total": total, "correct": correct, "acc": acc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/imagenet100_resnet34.yaml")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    model_name = cfg["model"]["name"]

    split_file = Path(cfg["output"]["split_file"])
    correct_clean_file = Path(cfg["output"]["correct_clean_file"])
    mapping_file = Path(cfg["output"]["mapping_file"])
    label_map_file = Path(cfg["dataset"]["label_map"])

    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")

    if not label_map_file.exists():
        raise FileNotFoundError(f"Label map not found: {label_map_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Filter reference samples and retain all clean calibration images")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Split file: {split_file}")
    print("=" * 80)

    split_data = load_json(split_file)
    label_map = load_json(label_map_file)

    model, transform, categories = load_target_model(model_name, device)

    local_to_1k = build_local_to_imagenet1k_mapping(label_map, categories)
    save_json(local_to_1k, mapping_file)

    output = {
        "meta": {
            "model": model_name,
            "device": str(device),
            "source_split_file": str(split_file),
            "label_map_file": str(label_map_file),
            "mapping_file": str(mapping_file),
            "all_clean_calibration": True
        },
        "classes": split_data["classes"],
        "splits": {},
        "stats": {},
    }

    for class_id in split_data["classes"]:
        output["splits"][class_id] = {
            "reference": [],
            "threshold": [{"path": path} for path in split_data["splits"][class_id]["threshold"]],
        }
        output["stats"][class_id] = {}

    split_names = ["reference"]

    for split_name in split_names:
        print("\n" + "=" * 80)
        print(f"Filtering split: {split_name}")
        print("=" * 80)

        records = build_records_for_split(split_data, split_name, local_to_1k)

        dataset = PathImageDataset(records, transform)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        kept_records, global_stats = filter_one_split(model, dataloader, records, device)

        print(f"{split_name}: total={global_stats['total']}, correct={global_stats['correct']}, acc={global_stats['acc']:.4f}")

        for rec in kept_records:
            class_id = rec["class_id"]
            output["splits"][class_id][split_name].append(rec)

        for class_id in split_data["classes"]:
            before = len(split_data["splits"][class_id][split_name])
            after = len(output["splits"][class_id][split_name])
            acc = after / before if before > 0 else 0.0

            output["stats"][class_id][split_name] = {
                "total": before,
                "correct": after,
                "acc": acc,
            }

    save_json(output, correct_clean_file)

    print("\n" + "=" * 80)
    print("Done.")
    print(f"Correct clean samples saved to: {correct_clean_file}")
    print(f"Local-to-ImageNet1K mapping saved to: {mapping_file}")
    print("=" * 80)

    print("\nExample per-class stats:")
    for class_id in split_data["classes"][:5]:
        print(class_id, output["stats"][class_id])


if __name__ == "__main__":
    main()
