import json
import time
from pathlib import Path
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

INDEX_URL = "https://portal.311.nyc.gov/report-problems/"

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "nyc311_documents.json"

TOPICS = {
    "Apartment Maintenance Complaint",
    "Illegal Parking",
    "Blocked Driveway",
    "Blocked Sidewalk or Street",
    "Noise Complaints",
    "Noise from Neighbor",
    "Noise from Construction",
    "Noise from Vehicle",
    "Noise from Street or Sidewalk",
    "Noise from Store or Business",
    "Noise from Bar, Club, or Restaurant",
    "Noise from Dog or Other Animal",
    "Noise from Alarm",
    "Noise from Air Conditioner or Ventilation Equipment",
    "Heat or Hot Water Complaint in a Residential Building",
    "Heat Complaint in a Commercial Building",
    "NYCHA Public Housing Maintenance Complaint",
    "Dirty Sidewalk",
    "Dirty Gutter",
    "Illegal Dumping",
    "Residential Pest Complaint",
    "Pothole or Cave-In on Street",
    "Pothole or Cave-In on Highway",
    "Street Light Complaint",
    "Street Repair Complaint",
    "Street Sign Complaint",
    "Street Sweeping Complaint",
    "Street Flooding",
    "Sidewalk Collapsed",
    "Trash or Debris in Street",
    "Trash, Recycling, or Compost Disposal Complaint",
    "Water Leak in a Building",
    "Water Leak on Street or Sidewalk",
    "Snow or Ice on Sidewalk",
    "NYC311 Accounts",
}


def collect_links(client: httpx.Client) -> dict[str, str]:
    response = client.get(INDEX_URL)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    links: dict[str, str] = {}

    for link in soup.select("a[href]"):
        title = " ".join(link.stripped_strings)
        href = str(link.get("href", ""))

        if title in TOPICS and "kanumber=" in href.lower():
            links[title] = urljoin(INDEX_URL, href)

    return links


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for element in soup.select("script, style, noscript, header, footer, nav, .modal"):
        element.decompose()

    content = soup.select_one("main, [role='main'], #mainContent")

    if content is None:
        content = soup

    lines = list(content.stripped_strings)

    if "Browse Topics" in lines:
        lines = lines[lines.index("Browse Topics") + 1 :]

    for marker in (
        "Lookup records",
        "Was this information helpful?",
        "Follow NYC311",
    ):
        if marker in lines:
            lines = lines[: lines.index(marker)]

    return "\n\n".join(lines).strip()


def collect() -> None:
    documents: list[dict[str, str]] = []

    with httpx.Client(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": "CityLensAI/0.1"},
    ) as client:
        links = collect_links(client)

        print(f"Found {len(links)} of {len(TOPICS)} articles")

        if not links:
            raise RuntimeError("No NYC311 article links found")

        for missing in sorted(TOPICS - links.keys()):
            print(f"Article not found: {missing}")

        for index, (title, url) in enumerate(links.items(), 1):
            print(
                f"[{index}/{len(links)}] {title}",
                flush=True,
            )

            response = client.get(url)
            response.raise_for_status()

            text = extract_text(response.text)

            if len(text) < 100:
                print("Skipping: insufficient article content")
                continue

            documents.append(
                {
                    "title": title,
                    "url": str(response.url),
                    "text": text,
                }
            )

            time.sleep(0.5)

    if not documents:
        raise RuntimeError("No documents collected")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(documents)} documents to {OUTPUT_PATH}")


if __name__ == "__main__":
    collect()
