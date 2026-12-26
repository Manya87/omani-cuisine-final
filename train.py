import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as functional
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_macro"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "omani_food_clip.pt"
REPORT_PATH = RESULTS_DIR / "training_report.json"
SEED = 42
MAX_EPOCHS = 100
BATCH_SIZE = 16
CLIP_ARCHITECTURE = "ViT-B-16"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CATEGORY_ALIASES = (("veg", "vegetarian"), ("non_veg", "non_vegetarian"))
CATEGORY_LABELS = {
    "veg": "Vegetarian",
    "vegetarian": "Vegetarian",
    "non_veg": "Non-Vegetarian",
    "non_vegetarian": "Non-Vegetarian",
}


def image_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def split_images(data_dir=DATA):
    if not data_dir.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {data_dir}")
    categories = [
        data_dir / alias
        for aliases in CATEGORY_ALIASES
        for alias in aliases
        if (data_dir / alias).is_dir()
    ]
    if categories:
        class_dirs = sorted(
            (
                dish
                for category in categories
                if category.is_dir()
                for dish in category.iterdir()
                if dish.is_dir()
            ),
            key=lambda path: (path.parent.name, path.name),
        )
    else:
        class_dirs = sorted(
            (path for path in data_dir.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )

    class_images = []
    digest_labels = defaultdict(set)
    image_digests = {}
    for class_dir in class_dirs:
        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        class_label = class_dir.relative_to(data_dir).as_posix()
        class_images.append((class_dir, images, class_label))
        for path in images:
            digest = image_digest(path)
            image_digests[path] = digest
            digest_labels[digest].add(class_label)

    classes = []
    class_categories = {}
    train_paths, train_labels = [], []
    validation_paths, validation_labels = [], []
    test_paths, test_labels = [], []
    counts = {}
    for class_dir, raw_images, class_label in class_images:
        images = []
        seen_digests = set()
        duplicate_count = 0
        for path in raw_images:
            digest = image_digests[path]
            if len(digest_labels[digest]) > 1 or digest in seen_digests:
                duplicate_count += 1
                continue
            seen_digests.add(digest)
            images.append(path)
        if not images:
            continue

        label = len(classes)
        classes.append(class_dir.name)
        class_categories[class_dir.name] = CATEGORY_LABELS.get(class_dir.parent.name)
        random.Random(SEED + label).shuffle(images)
        test_count = max(1, round(len(images) * 0.2)) if len(images) > 1 else 0
        test_images = images[:test_count]
        training_pool = images[test_count:]
        validation_count = (
            max(1, round(len(training_pool) * 0.125))
            if len(training_pool) > 1 else 0
        )
        validation_images = training_pool[:validation_count]
        training_images = training_pool[validation_count:]
        test_paths.extend(test_images)
        test_labels.extend([label] * len(test_images))
        validation_paths.extend(validation_images)
        validation_labels.extend([label] * len(validation_images))
        train_paths.extend(training_images)
        train_labels.extend([label] * len(training_images))
        counts[class_dir.name] = {
            "total": len(images),
            "raw_total": len(raw_images),
            "duplicate_images_excluded": duplicate_count,
            "train": len(training_images),
            "validation": validation_count,
            "test": test_count,
        }

    if len(classes) < 2:
        raise SystemExit("Add images to at least two dish folders before training.")
    return (
        classes,
        class_categories,
        counts,
        train_paths,
        train_labels,
        validation_paths,
        validation_labels,
        test_paths,
        test_labels,
    )


def add_training_images(
    data_dir,
    classes,
    class_categories,
    counts,
    train_paths,
    train_labels,
    validation_paths,
    test_paths,
):
    if not data_dir.is_dir():
        raise SystemExit(f"Additional training directory does not exist: {data_dir}")

    class_indices = {class_name: index for index, class_name in enumerate(classes)}
    categories = [
        (data_dir / alias, alias)
        for aliases in CATEGORY_ALIASES
        for alias in aliases
    ]
    categories = [(path, alias) for path, alias in categories if path.is_dir()]
    if not categories:
        raise SystemExit(
            "Additional training data must contain veg/non_veg or "
            "vegetarian/non_vegetarian folders."
        )

    seen_digests = {
        image_digest(path)
        for path in train_paths + validation_paths + test_paths
    }
    added_paths = []
    added_labels = []
    added_counts = {class_name: 0 for class_name in classes}
    duplicate_count = 0
    for category_dir, category_name in categories:
        for class_dir in sorted(category_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name not in class_indices:
                raise SystemExit(
                    f"Additional training class is not in the main dataset: "
                    f"{category_name}/{class_name}"
                )
            if class_categories.get(class_name) != CATEGORY_LABELS.get(category_name):
                raise SystemExit(
                    f"Additional training category does not match the main dataset: "
                    f"{category_name}/{class_name}"
                )
            for path in sorted(class_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                digest = image_digest(path)
                if digest in seen_digests:
                    duplicate_count += 1
                    continue
                seen_digests.add(digest)
                added_paths.append(path)
                added_labels.append(class_indices[class_name])
                added_counts[class_name] += 1

    if not added_paths:
        raise SystemExit(f"No unique images found in additional training data: {data_dir}")

    train_paths.extend(added_paths)
    train_labels.extend(added_labels)
    for class_name, count in added_counts.items():
        counts[class_name]["additional_train"] = count
    return len(added_paths), duplicate_count, added_counts


def encode_images(model, paths, preprocess, device):
    embeddings = []
    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start:start + BATCH_SIZE]
        batch_images = []
        for path in batch_paths:
            with Image.open(path) as image:
                batch_images.append(preprocess(image.convert("RGB")))
        images = torch.stack(batch_images).to(device)
        with torch.inference_mode():
            features = model.encode_image(images).float()
            embeddings.append(functional.normalize(features, dim=-1).cpu())
    return torch.cat(embeddings)


def evaluate_classifier(classifier, features, targets, classes):
    with torch.inference_mode():
        predictions = classifier(features).argmax(dim=1)
    correct = predictions.eq(targets)
    per_class = {}
    for label, class_name in enumerate(classes):
        indices = (targets == label).nonzero(as_tuple=True)[0]
        per_class[class_name] = {
            "correct": int(correct[indices].sum().item()),
            "total": int(len(indices)),
        }
    supported = [item for item in per_class.values() if item["total"]]
    macro_accuracy = (
        sum(item["correct"] / item["total"] for item in supported) / len(supported)
        if supported else None
    )
    return (
        correct.float().mean().item() if len(targets) else None,
        macro_accuracy,
        per_class,
    )


def class_weights(targets, class_count, weighting):
    if weighting == "none":
        return None
    counts = torch.bincount(targets, minlength=class_count).float().clamp_min(1)
    if weighting == "sqrt_inverse":
        weights = counts.mean() / counts.sqrt()
    elif weighting == "inverse":
        weights = counts.mean() / counts
    else:
        raise ValueError(f"Unknown class weighting: {weighting}")
    return weights / weights.mean()


def fit_candidate(
    train_features,
    train_targets,
    validation_features,
    validation_targets,
    classes,
    weighting,
):
    torch.manual_seed(SEED)
    classifier = torch.nn.Linear(train_features.shape[1], len(classes))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.01, weight_decay=0.01)
    weights = class_weights(train_targets, len(classes), weighting)
    best_accuracy = -1
    best_epoch = MAX_EPOCHS
    best_state = None

    for epoch in range(MAX_EPOCHS):
        classifier.train()
        permutation = torch.randperm(len(train_features))
        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]
            logits = classifier(train_features[indices])
            loss = functional.cross_entropy(
                logits,
                train_targets[indices],
                weight=weights,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if len(validation_targets):
            classifier.eval()
            accuracy, _, _ = evaluate_classifier(
                classifier, validation_features, validation_targets, classes
            )
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_epoch = epoch + 1
                best_state = {
                    name: value.detach().clone()
                    for name, value in classifier.state_dict().items()
                }

    if best_state is not None:
        classifier.load_state_dict(best_state)
    return classifier, best_epoch, best_accuracy


def fit_final_classifier(features, targets, classes, weighting, epochs):
    torch.manual_seed(SEED)
    classifier = torch.nn.Linear(features.shape[1], len(classes))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.01, weight_decay=0.01)
    weights = class_weights(targets, len(classes), weighting)
    for _ in range(epochs):
        permutation = torch.randperm(len(features))
        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]
            loss = functional.cross_entropy(
                classifier(features[indices]),
                targets[indices],
                weight=weights,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return classifier


def main():
    parser = argparse.ArgumentParser(
        description="Train a CLIP ViT-B/16 linear classifier on labeled dish folders."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA,
        help="Dataset root containing veg/non_veg or vegetarian/non_vegetarian folders.",
    )
    parser.add_argument(
        "--architecture",
        default=CLIP_ARCHITECTURE,
        help="OpenCLIP architecture name.",
    )
    parser.add_argument(
        "--additional-train-dir",
        type=Path,
        default=None,
        help=(
            "Optional extra training-only dataset with the same category/class "
            "folder layout; validation and test images remain unchanged."
        ),
    )
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    architecture = args.architecture
    additional_train_dir = (
        args.additional_train_dir.expanduser().resolve()
        if args.additional_train_dir else None
    )
    combination_report_path = data_dir / "combination_report.json"
    combination_report = (
        json.loads(combination_report_path.read_text(encoding="utf-8"))
        if combination_report_path.is_file()
        else None
    )
    curation_report_path = data_dir / "curation_report.json"
    curation_report = (
        json.loads(curation_report_path.read_text(encoding="utf-8"))
        if curation_report_path.is_file()
        else None
    )

    random.seed(SEED)
    torch.manual_seed(SEED)
    (
        classes,
        class_categories,
        counts,
        train_paths,
        train_labels,
        validation_paths,
        validation_labels,
        test_paths,
        test_labels,
    ) = split_images(data_dir)

    additional_training = None
    if additional_train_dir is not None:
        added_count, duplicate_count, added_counts = add_training_images(
            additional_train_dir,
            classes,
            class_categories,
            counts,
            train_paths,
            train_labels,
            validation_paths,
            test_paths,
        )
        additional_training = {
            "directory": additional_train_dir.name,
            "image_count": added_count,
            "duplicate_images_excluded": duplicate_count,
            "image_counts_by_class": {
                class_name: count
                for class_name, count in added_counts.items()
                if count
            },
        }
        print(
            f"Added {added_count} unique training-only images "
            f"({duplicate_count} duplicates excluded)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading CLIP {architecture} on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        architecture, pretrained="openai"
    )
    model = model.to(device).eval()

    train_features = encode_images(model, train_paths, preprocess, device)
    validation_features = (
        encode_images(model, validation_paths, preprocess, device)
        if validation_paths else torch.empty((0, train_features.shape[1]))
    )
    test_features = (
        encode_images(model, test_paths, preprocess, device)
        if test_paths else torch.empty((0, train_features.shape[1]))
    )
    train_targets = torch.tensor(train_labels, dtype=torch.long)
    validation_targets = torch.tensor(validation_labels, dtype=torch.long)
    test_targets = torch.tensor(test_labels, dtype=torch.long)

    candidates = {}
    for weighting in ("none", "sqrt_inverse", "inverse"):
        classifier, best_epoch, validation_accuracy = fit_candidate(
            train_features,
            train_targets,
            validation_features,
            validation_targets,
            classes,
            weighting,
        )
        _, validation_macro_accuracy, validation_per_class = evaluate_classifier(
            classifier, validation_features, validation_targets, classes
        )
        candidates[weighting] = {
            "classifier": classifier,
            "epochs": best_epoch,
            "validation_accuracy": validation_accuracy,
            "validation_macro_accuracy": validation_macro_accuracy,
            "per_class_validation": validation_per_class,
        }
        print(
            f"Validation {weighting}: "
            f"{validation_accuracy:.1%} at epoch {best_epoch}"
            if validation_accuracy is not None
            else f"Validation {weighting}: not measured"
        )

    selected_weighting = max(
        candidates,
        key=lambda name: candidates[name]["validation_accuracy"]
        if candidates[name]["validation_accuracy"] is not None else -1,
    )
    selected = candidates[selected_weighting]
    final_features = torch.cat((train_features, validation_features))
    final_targets = torch.cat((train_targets, validation_targets))
    classifier = fit_final_classifier(
        final_features,
        final_targets,
        classes,
        selected_weighting,
        selected["epochs"],
    )
    test_accuracy, test_macro_accuracy, per_class_test = evaluate_classifier(
        classifier, test_features, test_targets, classes
    )

    report = {
        "model": (
            f"CLIP {architecture} (OpenAI pretrained) with a trained linear "
            "classifier; class weighting selected on validation data"
        ),
        "evaluation": (
            "per-class deterministic train/validation/test split; validation selected "
            "class weighting and epoch count; test data was not used for model selection"
        ),
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "selected_epochs": selected["epochs"],
        "selected_class_weighting": selected_weighting,
        "validation_candidates": {
            name: {
                "accuracy_percent": round(
                    result["validation_accuracy"] * 100, 2
                ) if result["validation_accuracy"] is not None else None,
                "macro_accuracy_percent": round(
                    result["validation_macro_accuracy"] * 100, 2
                ) if result["validation_macro_accuracy"] is not None else None,
                "selected_epoch": result["epochs"],
            }
            for name, result in candidates.items()
        },
        "dataset_source": data_dir.name,
        "additional_training_data": additional_training,
        "curation": (
            {
                "minimum_images_per_class": curation_report[
                    "minimum_images_per_class"
                ],
                "input_class_count": curation_report["input_class_count"],
                "retained_class_count": curation_report["retained_class_count"],
                "input_image_count": curation_report["input_image_count"],
                "retained_image_count": curation_report["retained_image_count"],
                "manually_excluded_image_count": curation_report[
                    "manually_excluded_image_count"
                ],
            }
            if curation_report else None
        ),
        "class_count": len(classes),
        "classes": classes,
        "class_categories": class_categories,
        "image_counts": counts,
        "input_image_count": sum(item["raw_total"] for item in counts.values()),
        "duplicate_images_excluded": sum(
            item["duplicate_images_excluded"] for item in counts.values()
        ),
        "combination_cleanup": (
            {
                "raw_image_count": combination_report["raw_image_count"],
                "usable_image_count": combination_report["usable_image_count"],
                "duplicate_images_removed": combination_report[
                    "exact_duplicate_images_removed"
                ],
                "corrupt_images_removed": combination_report[
                    "corrupt_images_removed"
                ],
                "class_matching": combination_report["class_matching"],
            }
            if combination_report else None
        ),
        "validation_sample_count": len(validation_targets),
        "validation_class_count": sum(
            item["total"] > 0
            for item in selected["per_class_validation"].values()
        ),
        "validation_accuracy_percent": (
            round(selected["validation_accuracy"] * 100, 2)
            if selected["validation_accuracy"] is not None else None
        ),
        "validation_macro_accuracy_percent": (
            round(selected["validation_macro_accuracy"] * 100, 2)
            if selected["validation_macro_accuracy"] is not None else None
        ),
        "per_class_validation": selected["per_class_validation"],
        "test_sample_count": len(test_targets),
        "test_class_count": sum(
            item["total"] > 0 for item in per_class_test.values()
        ),
        "test_accuracy": test_accuracy,
        "test_accuracy_percent": (
            round(test_accuracy * 100, 2) if test_accuracy is not None else None
        ),
        "test_macro_accuracy": test_macro_accuracy,
        "test_macro_accuracy_percent": (
            round(test_macro_accuracy * 100, 2)
            if test_macro_accuracy is not None else None
        ),
        "per_class_test": per_class_test,
        "warning": (
            "The test set was held out from weighting and epoch selection but comes "
            "from the same supplied sources, not an independent external dataset. "
            "Results may not generalize to real-world photos; no accuracy target is guaranteed."
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": architecture,
        "pretrained": "openai",
        "classes": classes,
        "class_categories": class_categories,
        "embedding_dim": train_features.shape[1],
        "classifier_state_dict": classifier.state_dict(),
    }, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if test_accuracy is None:
        print("No test images; accuracy was not measured.")
    else:
        print(
            f"Final test accuracy: {test_accuracy:.1%} "
            f"({sum(item['correct'] for item in per_class_test.values())}/"
            f"{len(test_targets)} images across "
            f"{report['test_class_count']} classes)"
        )
        print(
            f"Test macro accuracy: {test_macro_accuracy:.1%} "
            f"across {report['test_class_count']} supported classes."
        )
    print(f"Trained classes: {len(classes)}.")
    print(
        "Exact duplicate images excluded: "
        f"{report['duplicate_images_excluded']} of {report['input_image_count']}."
    )
    print(f"Saved model head to {MODEL_PATH} and metrics to {REPORT_PATH}.")


if __name__ == "__main__":
    main()
