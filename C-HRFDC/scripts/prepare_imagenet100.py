import argparse
import json
import random
from pathlib import Path

import yaml
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(class_dir: Path):
    images = []
    for p in class_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(str(p))
    return sorted(images)


def load_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_class_list(classes, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in classes:
            f.write(c + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/imagenet100_resnet34.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    train_dir = Path(cfg["dataset"]["train_dir"])
    num_classes = int(cfg["dataset"]["num_classes"])
    seed = int(cfg["dataset"]["seed"])

    reference_per_class = int(cfg["split"]["reference_per_class"])
    threshold_per_class = int(cfg["split"]["threshold_per_class"])

    test_per_class = int(cfg["split"]["test_per_class"])
    class_list_file = Path(cfg["output"]["class_list_file"])
    split_file = Path(cfg["output"]["split_file"])

    random.seed(seed)

    if not train_dir.exists():
        raise FileNotFoundError(f"Train directory not found: {train_dir}")

    required_per_class = reference_per_class + threshold_per_class + test_per_class

    print("=" * 80)
    print("Preparing ImageNet-100 split")
    print(f"Train dir: {train_dir}")
    print(f"Required images per class: {required_per_class}")
    print("=" * 80)

    all_class_dirs = sorted([p for p in train_dir.iterdir() if p.is_dir()])
    candidate_classes = []

    for class_dir in tqdm(all_class_dirs, desc="Scanning classes"):
        images = list_images(class_dir)
        if len(images) >= required_per_class:
            candidate_classes.append((class_dir.name, images))

    print(f"Total classes found: {len(all_class_dirs)}")
    print(f"Classes with enough images: {len(candidate_classes)}")

    if len(candidate_classes) < num_classes:
        raise RuntimeError(
            f"Not enough classes. Need {num_classes}, but only found {len(candidate_classes)}."
        )

    selected = random.sample(candidate_classes, num_classes)
    selected = sorted(selected, key=lambda x: x[0])

    selected_class_ids = [item[0] for item in selected]

    split = {
        "meta": {
            "dataset": cfg["dataset"]["name"],
            "num_classes": num_classes,
            "seed": seed,
            "reference_per_class": reference_per_class,
            "threshold_per_class": threshold_per_class,
            "test_per_class": test_per_class,
        },
        "classes": selected_class_ids,
        "splits": {}
    }

    for class_id, images in selected:
        random.shuffle(images)

        reference = images[:reference_per_class]

        threshold_start = reference_per_class
        threshold_end = threshold_start + threshold_per_class
        threshold = images[threshold_start:threshold_end]

        split["splits"][class_id] = {
            "reference": reference,
            "threshold": threshold,
            "test": images[threshold_end:threshold_end + test_per_class],
        }

    save_class_list(selected_class_ids, class_list_file)
    save_json(split, split_file)

    print("=" * 80)
    print("Done.")
    print(f"Class list saved to: {class_list_file}")
    print(f"Split file saved to: {split_file}")
    print("Example selected classes:")
    for c in selected_class_ids[:10]:
        print(" ", c)
    print("=" * 80)


if __name__ == "__main__":
    main()
