"""Write a manifest for your own pages: NAME.png or NAME.jpg next to NAME.txt."""

import argparse
import json
from pathlib import Path

from ocr_gauntlet.utils import sha256


def make_manifest(folder: Path, reviewed: bool) -> Path:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg"})
    if not images:
        raise ValueError(f"No PNG or JPG file in {folder}")
    samples = []
    for image in images:
        text = image.with_suffix(".txt")
        if not text.exists():
            raise ValueError(f"{text.name} is missing: the text of {image.name}")
        reference = image.with_suffix(".reference.json")
        content = {"text": text.read_text(encoding="utf-8"), "output_format": "text"}
        reference.write_text(json.dumps(content, ensure_ascii=False, indent=2))
        samples.append(
            {
                "id": image.stem,
                "image": image.name,
                "reference": reference.name,
                "image_sha256": sha256(image),
                "reference_sha256": sha256(reference),
                "protocol": "all visible text in reading order",
                "reviewed": reviewed,
            }
        )
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "samples": samples}, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--reviewed",
        action="store_true",
        help="you compared every text with its image; without it no page gets a score",
    )
    args = parser.parse_args()
    print(make_manifest(args.folder, args.reviewed))
