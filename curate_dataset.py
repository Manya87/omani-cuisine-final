import argparse
import csv
import json
import shutil
import uuid
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
SOURCE_DATA = ROOT / "dataset_combined_raw"
OUTPUT_DATA = ROOT / "dataset_curated"
EXCLUSIONS_PATH = ROOT / "curation_exclusions.csv"
MANIFEST_FIELDS = [
    "combined_file",
    "source_dataset",
    "source_file",
    "source_url",
    "license",
    "artist",
    "decision",
]


def read_exclusions(path):
    exclusions = {}
    with path.open(newline="", encoding="utf-8") as exclusions_file:
        reader = csv.DictReader(exclusions_file)
        if reader.fieldnames != ["source_file", "reason"]:
            raise SystemExit(
                "Curation exclusions must have source_file,reason columns."
            )
        for row in reader:
            source_file = row["source_file"].strip().replace("\\", "/")
            reason = row["reason"].strip()
            if not source_file or not reason:
                raise SystemExit("Every curation exclusion needs a source and reason.")
            if source_file in exclusions:
                raise SystemExit(f"Duplicate curation exclusion: {source_file}")
            exclusions[source_file] = reason
    return exclusions


def relative_path(value):
    parts = PurePosixPath(value).parts
    if (
        len(parts) != 3
        or parts[0] not in {"veg", "non_veg"}
        or any(part in {"", ".", ".."} or ":" in part for part in parts)
    ):
        raise SystemExit(f"Unsafe combined dataset path: {value}")
    return Path(*parts)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a traceable training copy with low-count classes and "
            "manually reviewed label errors excluded."
        )
    )
    parser.add_argument("--source", type=Path, default=SOURCE_DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT_DATA)
    parser.add_argument("--exclusions", type=Path, default=EXCLUSIONS_PATH)
    parser.add_argument("--minimum-images-per-class", type=int, default=15)
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    exclusions_path = args.exclusions.expanduser().resolve()
    minimum = args.minimum_images_per_class
    if minimum < 1:
        raise SystemExit("--minimum-images-per-class must be at least 1.")
    if not source.is_dir():
        raise SystemExit(f"Source dataset not found: {source}")
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")
    manifest_path = source / "provenance_manifest.csv"
    if not manifest_path.is_file():
        raise SystemExit(f"Provenance manifest not found: {manifest_path}")
    if not exclusions_path.is_file():
        raise SystemExit(f"Curation exclusions not found: {exclusions_path}")

    exclusions = read_exclusions(exclusions_path)
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise SystemExit(f"Unexpected provenance columns in {manifest_path}")
        records = list(reader)

    input_class_counts = Counter()
    class_counts = Counter()
    seen_sources = set()
    for record in records:
        relative = relative_path(record["combined_file"])
        image_path = source / relative
        if not image_path.is_file():
            raise SystemExit(f"Manifest image is missing: {image_path}")
        source_file = record["source_file"].replace("\\", "/")
        if source_file in seen_sources:
            raise SystemExit(f"Duplicate source file in provenance: {source_file}")
        seen_sources.add(source_file)
        record["source_file"] = source_file
        record["relative_path"] = relative
        input_class_counts[relative.parts[:2]] += 1
        if source_file not in exclusions:
            class_counts[relative.parts[:2]] += 1

    unknown_exclusions = sorted(set(exclusions) - seen_sources)
    if unknown_exclusions:
        raise SystemExit(
            "Curation exclusions do not match the source manifest: "
            + ", ".join(unknown_exclusions)
        )

    kept_classes = {
        class_key
        for class_key, count in class_counts.items()
        if count >= minimum
    }
    if not kept_classes:
        raise SystemExit("No classes meet the selected minimum image count.")

    staging = output.with_name(output.name + ".staging-" + uuid.uuid4().hex)
    kept_records = []
    excluded_rows = []
    excluded_by_class = Counter()
    manually_excluded_count = 0
    try:
        staging.mkdir(parents=True)
        for record in records:
            class_key = record["relative_path"].parts[:2]
            source_file = record["source_file"]
            if source_file in exclusions:
                decision = "excluded"
                reason = exclusions[source_file]
                manually_excluded_count += 1
                excluded_by_class[class_key] += 1
            elif class_key not in kept_classes:
                decision = "excluded"
                reason = (
                    f"class has {class_counts[class_key]} images; "
                    f"minimum is {minimum}"
                )
                excluded_by_class[class_key] += 1
            else:
                decision = "kept"
                reason = ""
                relative = record["relative_path"]
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, destination)
                kept_records.append({
                    field: record[field]
                    for field in MANIFEST_FIELDS
                })

            if decision == "excluded":
                excluded_rows.append({
                    "source_file": source_file,
                    "combined_file": record["combined_file"],
                    "reason": reason,
                })

        with (staging / "provenance_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(kept_records)

        with (staging / "curation_manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as curation_file:
            fields = ["source_file", "combined_file", "decision", "reason"]
            writer = csv.DictWriter(curation_file, fieldnames=fields)
            writer.writeheader()
            excluded_by_source = {
                row["source_file"]: row for row in excluded_rows
            }
            for record in records:
                source_file = record["source_file"]
                excluded = excluded_by_source.get(source_file)
                writer.writerow({
                    "source_file": source_file,
                    "combined_file": record["combined_file"],
                    "decision": "excluded" if excluded else "kept",
                    "reason": excluded["reason"] if excluded else "",
                })

        retained_counts = Counter(
            PurePosixPath(record["combined_file"]).parts[:2]
            for record in kept_records
        )
        combination_report = source / "combination_report.json"
        if combination_report.is_file():
            shutil.copy2(combination_report, staging / combination_report.name)

        report = {
            "source_dataset": source.name,
            "minimum_images_per_class": minimum,
            "input_class_count": len(input_class_counts),
            "input_image_count": len(records),
            "retained_class_count": len(kept_classes),
            "retained_image_count": len(kept_records),
            "manually_excluded_image_count": manually_excluded_count,
            "class_exclusions": {
                "/".join(class_key): {
                    "image_count": class_counts[class_key],
                    "reason": f"fewer than {minimum} images per class",
                }
                for class_key in sorted(class_counts)
                if class_key not in kept_classes
            },
            "manually_excluded_images": [
                {"source_file": name, "reason": reason}
                for name, reason in sorted(exclusions.items())
            ],
            "retained_classes": {
                "/".join(class_key): retained_counts[class_key]
                for class_key in sorted(kept_classes)
            },
            "curation_manifest": "curation_manifest.csv",
            "provenance_manifest": "provenance_manifest.csv",
        }
        (staging / "curation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    print(
        f"Curated dataset: {output}\n"
        f"Classes retained: {report['retained_class_count']} of "
        f"{report['input_class_count']}\n"
        f"Images retained: {report['retained_image_count']} of "
        f"{report['input_image_count']}\n"
        f"Clear image-label errors excluded: {manually_excluded_count}"
    )


if __name__ == "__main__":
    main()
