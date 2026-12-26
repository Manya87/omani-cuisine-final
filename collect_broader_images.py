"""Download a curated set of broader Commons dish examples with license metadata."""
import csv
import hashlib
import html
import io
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import requests
from PIL import Image

PROJECT = Path(__file__).resolve().parent
DATASET = PROJECT / "dataset"
REPORT = PROJECT / "auto_collection_report.csv"
API_HEADERS = {
    "User-Agent": "OmaniCuisineEducationProject/1.0 (educational image dataset)"
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CURATED_FILES = {
    ("veg", "hummus"): [
        "Hummus from The Nile.jpg",
        "02021 0752 (2) Hummus, Vegan food in Poland.jpg",
    ],
    ("veg", "falafel"): ["1 falafel.jpg", "13 falafels.jpg"],
    ("veg", "lentil_soup"): [
        "EgFoodLentilSoup.jpg",
        "Bowl of lentil soup with green and red lentils.jpg",
    ],
    ("veg", "cucumber_salad"): [
        "Cucumber salad (7583512640).jpg",
        "Cucumber salad green onions dill.jpg",
    ],
    ("non_veg", "machboos"): ["Machboos.JPG"],
    ("non_veg", "harees"): [
        "Al fanar harees (7797136886).jpg",
        "Harees.JPG",
        "Harressa or Harees.jpeg",
    ],
    ("non_veg", "mishkak"): [
        "%D8%A7%D9%84%D9%85%D8%B4%D8%A7%D9%83%D9%8A%D9%83_%D8%A7%D9%84%D8%B9%D9%85%D8%A7%D9%86%D9%8A%D8%A9.jpg"
    ],
    ("non_veg", "maraq"): ["Maraq.jpg"],
    ("non_veg", "squid_kebab"): ["Squid Kebab.jpg"],
    ("non_veg", "chicken_biryani"): [
        "Chicken biryani 02-06-2015 (India).jpg",
        "A picture of chicken biryani.jpg",
    ],
    ("non_veg", "grilled_fish"): [
        "Yakizakana.jpg",
        "Grilled ayu (28381314160).jpg",
    ],
    ("non_veg", "chicken_curry"): [
        "Chicken curry (1063851172).jpg",
        "Chicken Curry (2950892761).jpg",
    ],
    ("non_veg", "fish_curry"): [
        "Fish Curry.JPG",
        "Fish curry cooked with pot tamarind.jpg",
    ],
    ("non_veg", "fish_and_rice"): ["Fish And Rice.jpg"],
}


class OriginalFileParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current_href = None
        self.current_text = []
        self.original_url = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.current_href = dict(attrs).get("href")
            self.current_text = []

    def handle_data(self, data):
        if self.current_href:
            self.current_text.append(data)

    def handle_endtag(self, tag):
        if tag != "a" or not self.current_href:
            return
        if "".join(self.current_text).strip().lower() == "original file":
            self.original_url = self.current_href
        self.current_href = None
        self.current_text = []


def file_page_url(title):
    normalized_title = unquote(title).replace(" ", "_")
    return "https://commons.wikimedia.org/wiki/File:" + quote(
        normalized_title, safe="()_,.-"
    )


def thumbnail_url(original_url):
    parsed = urlsplit(html.unescape(original_url))
    prefix = "/wikipedia/commons/"
    if parsed.netloc != "upload.wikimedia.org" or not parsed.path.startswith(prefix):
        raise ValueError(f"Unexpected Commons original image URL: {original_url}")
    relative_path = parsed.path[len(prefix):]
    filename = unquote(relative_path.rsplit("/", 1)[-1])
    thumbnail_path = (
        prefix + "thumb/" + relative_path + "/1280px-"
        + quote(filename, safe="()_,.-")
    )
    return urlunsplit((parsed.scheme, parsed.netloc, thumbnail_path, "", ""))


def parse_license(wikitext):
    if re.search(r"\{\{\s*PD-[^}|}]+", wikitext, re.IGNORECASE):
        return "Public domain"
    if re.search(r"\{\{\s*(?:self\|)?cc-zero\b", wikitext, re.IGNORECASE):
        return "CC0 1.0"
    match = re.search(
        r"\bcc-by(?P<share>-sa)?[ -](?P<version>\d+\.\d+)",
        wikitext,
        re.IGNORECASE,
    )
    if not match:
        raise ValueError("No recognized CC BY, CC BY-SA, CC0, or public-domain license.")
    license_type = "CC BY-SA" if match.group("share") else "CC BY"
    return f"{license_type} {match.group('version')}"


def parse_artist(wikitext):
    match = re.search(
        r"(?im)^\s*\|\s*author\s*=\s*(.*?)(?=\r?\n\s*\||\r?\n\s*}})",
        wikitext,
    )
    if not match:
        return ""
    value = match.group(1).strip()
    value = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", value)
    value = re.sub(r"\[\[([^\]]+)\]\]", r"\1", value)
    value = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    return re.sub(r"\s+", " ", value).strip()[:300]


def existing_hashes():
    hashes = set()
    for path in DATASET.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            digest = hashlib.sha1(path.read_bytes()).hexdigest()
            hashes.add(digest)
    return hashes


def existing_sources():
    if not REPORT.exists():
        return set()
    with REPORT.open(newline="", encoding="utf-8") as report_file:
        return {
            row["source"]
            for row in csv.DictReader(report_file)
            if row.get("source")
        }


def main():
    session = requests.Session()
    image_hashes = existing_hashes()
    sources = existing_sources()
    report_fields = ["category", "class", "file", "source", "license", "artist", "decision"]

    with REPORT.open("a", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=report_fields)
        for (category, class_name), titles in CURATED_FILES.items():
            destination = DATASET / category / class_name
            destination.mkdir(parents=True, exist_ok=True)
            count = len([
                path for path in destination.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ])

            for encoded_title in titles:
                source = file_page_url(encoded_title)
                if source in sources:
                    continue
                page_response = session.get(source, headers=API_HEADERS, timeout=30)
                page_response.raise_for_status()
                parser = OriginalFileParser()
                parser.feed(page_response.text)
                if not parser.original_url:
                    raise ValueError(f"Commons file page has no original image URL: {source}")

                raw_response = session.get(
                    source + "?action=raw", headers=API_HEADERS, timeout=30
                )
                raw_response.raise_for_status()
                license_name = parse_license(raw_response.text)
                artist = parse_artist(raw_response.text)

                time.sleep(15)
                image_response = session.get(
                    thumbnail_url(parser.original_url),
                    headers=API_HEADERS,
                    timeout=45,
                )
                image_response.raise_for_status()
                with Image.open(io.BytesIO(image_response.content)) as source_image:
                    if min(source_image.size) < 128:
                        print(f"Skipping low-resolution image: {source}")
                        continue
                    image = source_image.convert("RGB")
                    image.thumbnail((1280, 1280))

                image_buffer = io.BytesIO()
                image.save(image_buffer, format="JPEG", quality=90)
                image_bytes = image_buffer.getvalue()
                digest = hashlib.sha1(image_bytes).hexdigest()
                if digest in image_hashes:
                    print(f"Skipping duplicate image: {source}")
                    continue

                filename = f"{class_name}_{count:03d}.jpg"
                while (destination / filename).exists():
                    count += 1
                    filename = f"{class_name}_{count:03d}.jpg"
                (destination / filename).write_bytes(image_bytes)
                image_hashes.add(digest)
                sources.add(source)
                count += 1
                writer.writerow({
                    "category": category,
                    "class": class_name,
                    "file": filename,
                    "source": source,
                    "license": license_name,
                    "artist": artist,
                    "decision": "NEEDS VISUAL REVIEW: broader dish class; not necessarily Omani-specific",
                })
                report_file.flush()
                print(f"{category}/{class_name}: saved {filename} ({license_name})")

    print("Review downloaded photos and attributions before training.")


if __name__ == "__main__":
    main()
