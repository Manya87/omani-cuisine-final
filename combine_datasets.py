import argparse
import csv
import hashlib
import json
import shutil
import uuid
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
PROJECT_DATA = ROOT / "dataset"
OUTPUT_DATA = ROOT / "dataset_combined"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ZIP_CATEGORIES = {
    "vegetarian": "veg",
    "non_vegetarian": "non_veg",
    "veg": "veg",
    "non_veg": "non_veg",
}
RAW_DATA_CATEGORIES = {
    "omani_halwa": "veg",
    "omani_luqaimat": "veg",
    "omani_ragag_bread": "veg",
    "omani_harees": "non_veg",
    "omani_madrouba": "non_veg",
    "omani_majboos": "non_veg",
    "omani_marqooq": "non_veg",
    "omani_mashuai": "non_veg",
    "omani_mishkak": "non_veg",
    "omani_shuwa": "non_veg",
}


def verify_and_hash(data):
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as error:
        return None, str(error)
    return hashlib.sha256(data).hexdigest(), None


def project_records(data_dir, rejected):
    records = []
    for category in ("veg", "non_veg"):
        category_dir = data_dir / category
        if not category_dir.is_dir():
            continue
        for dish_dir in sorted(category_dir.iterdir()):
            if not dish_dir.is_dir():
                continue
            for path in sorted(dish_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                data = path.read_bytes()
                digest, error = verify_and_hash(data)
                if error:
                    rejected.append({
                        "source": "project_dataset",
                        "file": str(path.relative_to(data_dir)),
                        "reason": "corrupt_image: " + error,
                    })
                    continue
                records.append({
                    "category": category,
                    "dish": dish_dir.name,
                    "source": "project_dataset",
                    "source_file": str(path),
                    "display_source_file": str(path.relative_to(data_dir)).replace("\\", "/"),
                    "extension": path.suffix.lower(),
                    "digest": digest,
                })
    return records


def zip_records(archive, rejected):
    records = []
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        if entry.filename.startswith(("/", "\\")) or "\\" in entry.filename:
            raise ValueError(f"Unsafe path in supplied ZIP: {entry.filename}")
        parts = PurePosixPath(entry.filename).parts
        if ".." in parts or any(":" in part for part in parts):
            raise ValueError(f"Unsafe path in supplied ZIP: {entry.filename}")
        if Path(parts[-1]).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if len(parts) == 4 and parts[0] == "collected_images":
            if parts[1] not in ZIP_CATEGORIES:
                continue
            category = ZIP_CATEGORIES[parts[1]]
            dish = parts[2]
            source = "provided_zip"
        elif (
            len(parts) == 3
            and parts[0] == "raw_data"
            and parts[1].endswith("_images")
        ):
            dish = parts[1][:-len("_images")]
            if dish not in RAW_DATA_CATEGORIES:
                raise ValueError(f"No veg/non-veg mapping for raw ZIP class: {dish}")
            category = RAW_DATA_CATEGORIES[dish]
            source = "raw_data_zip"
        else:
            continue

        data = archive.read(entry)
        digest, error = verify_and_hash(data)
        if error:
            rejected.append({
                "source": "provided_zip",
                "file": entry.filename,
                "reason": "corrupt_image: " + error,
            })
            continue
        records.append({
            "category": category,
            "dish": dish,
            "source": source,
            "source_file": entry.filename,
            "display_source_file": entry.filename,
            "zip_entry": entry,
            "extension": Path(parts[-1]).suffix.lower(),
            "digest": digest,
        })
    return records


def read_record(record, archive):
    if record["source"] == "project_dataset":
        return Path(record["source_file"]).read_bytes()
    return archive.read(record["zip_entry"])


def main():
    parser = argparse.ArgumentParser(
        description="Combine project images with a supported dish-image ZIP without changing either source."
    )
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--project-data", type=Path, default=PROJECT_DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT_DATA)
    args = parser.parse_args()

    zip_path = args.zip_path.expanduser().resolve()
    project_data = args.project_data.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not zip_path.is_file():
        raise SystemExit(f"ZIP file not found: {zip_path}")
    if not project_data.is_dir():
        raise SystemExit(f"Project dataset not found: {project_data}")
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output}")

    staging = output.with_name(output.name + ".staging-" + uuid.uuid4().hex)
    rejected = []
    try:
        attribution_by_file = {}
        attribution_path = ROOT / "auto_collection_report.csv"
        if attribution_path.is_file():
            with attribution_path.open(newline="", encoding="utf-8") as attribution_file:
                for row in csv.DictReader(attribution_file):
                    key = (row.get("category"), row.get("class"), row.get("file"))
                    attribution_by_file[key] = {
                        "source_dataset": "project_dataset",
                        "source_file": row.get("file", ""),
                        "source_url": row.get("source", ""),
                        "license": row.get("license", ""),
                        "artist": row.get("artist", ""),
                        "decision": row.get("decision", ""),
                    }

        prior_manifest = project_data / "provenance_manifest.csv"
        if prior_manifest.is_file():
            with prior_manifest.open(newline="", encoding="utf-8") as manifest_file:
                for row in csv.DictReader(manifest_file):
                    parts = PurePosixPath(row.get("combined_file", "")).parts
                    if len(parts) == 3:
                        attribution_by_file[(parts[0], parts[1], parts[2])] = row

        with ZipFile(zip_path) as archive:
            records = project_records(project_data, rejected)
            records.extend(zip_records(archive, rejected))
            if not records:
                raise SystemExit("No supported, readable images found in either dataset.")

            digest_groups = defaultdict(list)
            for record in records:
                digest_groups[record["digest"]].append(record)

            kept = []
            duplicate_files_removed = 0
            duplicate_groups_removed = 0
            same_class_duplicate_files_removed = 0
            for group in digest_groups.values():
                labels = {(item["category"], item["dish"]) for item in group}
                if len(labels) > 1:
                    duplicate_groups_removed += 1
                    duplicate_files_removed += len(group)
                    for item in group:
                        rejected.append({
                            "source": item["source"],
                            "file": item["display_source_file"],
                            "reason": "exact_duplicate_with_conflicting_class_labels",
                        })
                else:
                    kept.append(group[0])
                    duplicate_count = len(group) - 1
                    same_class_duplicate_files_removed += duplicate_count
                    duplicate_files_removed += duplicate_count
                    for item in group[1:]:
                        rejected.append({
                            "source": item["source"],
                            "file": item["display_source_file"],
                            "reason": "exact_duplicate_within_class",
                        })

            staging.mkdir(parents=True)
            class_counts = defaultdict(Counter)
            next_file_number = Counter()
            manifest_rows = []
            for record in sorted(
                kept,
                key=lambda item: (item["category"], item["dish"], item["source"], item["source_file"]),
            ):
                category_dir = staging / record["category"] / record["dish"]
                category_dir.mkdir(parents=True, exist_ok=True)
                key = (record["category"], record["dish"])
                next_file_number[key] += 1
                filename = f"image_{next_file_number[key]:04d}{record['extension']}"
                destination = category_dir / filename
                destination.write_bytes(read_record(record, archive))
                relative_output = destination.relative_to(staging).as_posix()
                attribution = attribution_by_file.get(
                    (
                        record["category"],
                        record["dish"],
                        Path(record["display_source_file"]).name,
                    ),
                    {},
                ) if record["source"] == "project_dataset" else {}
                manifest_rows.append({
                    "combined_file": relative_output,
                    "source_dataset": attribution.get("source_dataset", record["source"]),
                    "source_file": attribution.get("source_file", record["display_source_file"]),
                    "source_url": attribution.get(
                        "source_url", attribution.get("source", "")
                    ),
                    "license": attribution.get("license", ""),
                    "artist": attribution.get("artist", ""),
                    "decision": attribution.get("decision", ""),
                })
                class_counts[key]["total"] += 1
                class_counts[key][record["source"]] += 1

            manifest_fields = [
                "combined_file",
                "source_dataset",
                "source_file",
                "source_url",
                "license",
                "artist",
                "decision",
            ]
            with (staging / "provenance_manifest.csv").open(
                "w", newline="", encoding="utf-8"
            ) as manifest_file:
                writer = csv.DictWriter(manifest_file, fieldnames=manifest_fields)
                writer.writeheader()
                writer.writerows(manifest_rows)

        class_summary = {
            f"{category}/{dish}": dict(counts)
            for (category, dish), counts in sorted(class_counts.items())
        }
        category_summary = Counter(category for category, _ in class_counts)
        report = {
            "inputs": {
                "project_dataset": project_data.name,
                "provided_zip": zip_path.name,
            },
            "class_matching": "Exact folder names within the same veg/non_veg category only.",
            "raw_data_category_mapping": RAW_DATA_CATEGORIES,
            "provenance_manifest": "provenance_manifest.csv",
            "raw_image_count": len(records) + sum(
                item["reason"].startswith("corrupt_image:")
                for item in rejected
            ),
            "usable_image_count": sum(item["total"] for item in class_counts.values()),
            "class_count": len(class_counts),
            "classes_by_category": dict(category_summary),
            "duplicate_groups_with_conflicting_labels_removed": duplicate_groups_removed,
            "exact_duplicate_images_removed": duplicate_files_removed,
            "same_class_duplicate_images_removed": same_class_duplicate_files_removed,
            "corrupt_images_removed": sum(
                item["reason"].startswith("corrupt_image:")
                for item in rejected
            ),
            "rejected_images": rejected,
            "classes": class_summary,
        }
        (staging / "combination_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    print(f"Combined dataset: {output}")
    print(f"Classes: {report['class_count']}; images retained: {report['usable_image_count']}")
    print(
        "Exact duplicates removed: "
        f"{report['exact_duplicate_images_removed']} "
        f"(conflicting-label groups: "
        f"{report['duplicate_groups_with_conflicting_labels_removed']})."
    )
    print(f"Corrupt images removed: {report['corrupt_images_removed']}")
    print(f"Details: {output / 'combination_report.json'}")


if __name__ == "__main__":
    main()
