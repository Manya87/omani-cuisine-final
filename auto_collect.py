"""Collect exact-name Wikimedia Commons image candidates for each dish.
Metadata matches are not visual verification; review images before training.
"""
import csv
import hashlib
import html
import io
import json
import re
import time
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "dataset"
REPORT = PROJECT / "auto_collection_report.csv"
RECIPES = json.loads((PROJECT / "recipes.json").read_text(encoding="utf-8"))
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {
    "User-Agent": "OmaniCuisineEducationProject/1.0 (educational image dataset)"
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
TARGET_PER_DISH = 100
NON_PHOTO_TITLE_MARKERS = {
    "diagram", "icon", "ingredient", "ingredients", "infographic", "logo",
    "menu", "prep", "preparation", "recipe", "recipes",
}


class CommonsApiError(RuntimeError):
    pass


def plain(text):
    return html.unescape(
        re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or ""))
    ).strip()


def tokens(text):
    return re.findall(r"[a-z]+", text.lower().replace("-", " "))


def exact_match(name, text):
    expected = tokens(name)
    actual = tokens(text)
    return bool(expected) and any(
        actual[index:index + len(expected)] == expected
        for index in range(len(actual) - len(expected) + 1)
    )


def is_dish_photo_title(name, title):
    title_tokens = tokens(title)
    return (
        exact_match(name, title)
        and not NON_PHOTO_TITLE_MARKERS.intersection(title_tokens)
    )


def recognized_license(name):
    return name.startswith(("CC ", "CC0")) or name == "Public domain"


def request_json(session, params):
    for attempt in range(4):
        try:
            response = session.get(API, params=params, headers=HEADERS, timeout=30)
            if response.status_code in (429, 503) and attempt < 3:
                delay = response.headers.get("Retry-After")
                time.sleep(float(delay) if delay and delay.isdigit() else 2 ** attempt * 5)
                continue
            response.raise_for_status()
            data = response.json()
            error = data.get("error")
            if error:
                code = error.get("code", "unknown")
                if code in ("cirrussearch-too-busy-error", "ratelimited") and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise CommonsApiError(f"{code}: {error.get('info', 'API request failed')}")
            return data
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt * 2)


def download_image(session, info):
    urls = [info.get("thumburl"), info.get("url")]
    last_error = None
    for url in dict.fromkeys(candidate for candidate in urls if candidate):
        for attempt in range(3):
            try:
                response = session.get(url, headers=HEADERS, timeout=30)
                if response.status_code in (429, 503):
                    last_error = requests.HTTPError(
                        f"HTTP {response.status_code} downloading {url}"
                    )
                    if attempt < 2:
                        delay = response.headers.get("Retry-After")
                        time.sleep(float(delay) if delay and delay.isdigit() else 5 * (attempt + 1))
                        continue
                    break
                response.raise_for_status()
                return response.content
            except requests.RequestException as error:
                last_error = error
                if attempt < 2:
                    time.sleep(2 ** attempt)
    raise requests.RequestException(f"Could not download image: {last_error}")


def sha1_file(path):
    digest = hashlib.sha1()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate_existing_folders():
    for key, recipe in RECIPES.items():
        category = "veg" if recipe["category"] == "Vegetarian" else "non_veg"
        destination = ROOT / category / key
        destination.mkdir(parents=True, exist_ok=True)
        old_folder = ROOT / key
        if not old_folder.is_dir():
            continue
        for image in old_folder.iterdir():
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target = destination / image.name
            if target.exists():
                stem, suffix, index = image.stem, image.suffix, 1
                while target.exists():
                    target = destination / f"{stem}_{index}{suffix}"
                    index += 1
            image.replace(target)
        if not any(old_folder.iterdir()):
            old_folder.rmdir()


def existing_report_rows():
    if not REPORT.exists():
        return {}
    with REPORT.open(newline="", encoding="utf-8") as report_file:
        return {
            (row.get("class"), row.get("file")): row
            for row in csv.DictReader(report_file)
            if row.get("class") and row.get("file") and row.get("source")
        }


def main():
    previous_rows = existing_report_rows()
    migrate_existing_folders()
    report_fields = ["category", "class", "file", "source", "license", "artist", "decision"]
    session = requests.Session()
    seen_hashes = set()
    seen_sources = set()
    for key in RECIPES:
        category = "veg" if RECIPES[key]["category"] == "Vegetarian" else "non_veg"
        destination = ROOT / category / key
        for image in destination.iterdir():
            previous = previous_rows.get((key, image.name))
            if previous and previous.get("source"):
                seen_sources.add(previous["source"])
    for image in ROOT.rglob("*"):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                seen_hashes.add(sha1_file(image))
            except OSError as error:
                print(f"Could not read existing image {image}: {error}")

    with REPORT.open("w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=report_fields)
        writer.writeheader()
        for key, recipe in RECIPES.items():
            category = "veg" if recipe["category"] == "Vegetarian" else "non_veg"
            destination = ROOT / category / key
            existing = sorted(
                path for path in destination.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            count = len(existing)
            for image in existing:
                previous = previous_rows.get((key, image.name))
                writer.writerow({
                    "category": category,
                    "class": key,
                    "file": image.name,
                    "source": previous.get("source", "") if previous else "",
                    "license": previous.get("license", "") if previous else "",
                    "artist": previous.get("artist", "") if previous else "",
                    "decision": (
                        "NEEDS VISUAL REVIEW: exact-name metadata match; not visually verified"
                        if previous else "EXISTING IMAGE: attribution not recorded; needs review"
                    ),
                })
            if count >= TARGET_PER_DISH:
                print(f"{key}: {count} images (target reached)")
                continue

            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f'"{recipe["name"]}" filetype:bitmap',
                "gsrnamespace": 6,
                "gsrlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 640,
                "format": "json",
            }
            try:
                while count < TARGET_PER_DISH:
                    data = request_json(session, params)
                    pages = data.get("query", {}).get("pages", {}).values()
                    for page in pages:
                        title = page.get("title", "")
                        info = (page.get("imageinfo") or [{}])[0]
                        metadata = info.get("extmetadata", {})
                        license_name = plain(
                            metadata.get("LicenseShortName", {}).get("value", "")
                        )
                        artist = plain(metadata.get("Artist", {}).get("value", ""))[:300]
                        if not is_dish_photo_title(recipe["name"], title):
                            continue
                        if not recognized_license(license_name):
                            continue
                        url = info.get("thumburl") or info.get("url")
                        if not url:
                            continue
                        source = "https://commons.wikimedia.org/wiki/" + title.replace(" ", "_")
                        if source in seen_sources:
                            continue

                        try:
                            content = download_image(session, info)
                            with Image.open(io.BytesIO(content)) as source_image:
                                if min(source_image.size) < 128:
                                    continue
                                image = source_image.convert("RGB")
                            normalized = io.BytesIO()
                            image.save(normalized, format="JPEG", quality=90)
                            image_bytes = normalized.getvalue()
                            digest = hashlib.sha1(image_bytes).hexdigest()
                            if digest in seen_hashes:
                                continue
                            index = count
                            filename = f"{key}_{index:03d}.jpg"
                            while (destination / filename).exists():
                                index += 1
                                filename = f"{key}_{index:03d}.jpg"
                            (destination / filename).write_bytes(image_bytes)
                        except (requests.RequestException, OSError, UnidentifiedImageError) as error:
                            print(f"{key}: could not download {title}: {error}")
                            continue

                        seen_hashes.add(digest)
                        seen_sources.add(source)
                        count += 1
                        writer.writerow({
                            "category": category,
                            "class": key,
                            "file": filename,
                            "source": source,
                            "license": license_name,
                            "artist": artist,
                            "decision": "NEEDS VISUAL REVIEW: exact-name metadata match; not visually verified",
                        })
                        report_file.flush()
                        time.sleep(0.5)

                    continuation = data.get("continue")
                    if not continuation or count >= TARGET_PER_DISH:
                        break
                    params.update(continuation)
                    time.sleep(1)
            except (requests.RequestException, CommonsApiError) as error:
                writer.writerow({
                    "category": category,
                    "class": key,
                    "file": "",
                    "source": "",
                    "license": "",
                    "artist": "",
                    "decision": f"SEARCH FAILED: {error}",
                })

            print(f"{key}: {count}/{TARGET_PER_DISH} exact-name candidates")
            report_file.flush()
            time.sleep(1)

    print(f"Finished. Review every image and attribution in {REPORT.name}.")


if __name__ == "__main__":
    main()
