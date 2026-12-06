#!/usr/bin/env python3
"""Prepare the local screenshot and pinned README for the Andarium benchmark."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from benchmark import CASE_DIRECTORY


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screenshot", type=Path, help="local PNG for the benchmark")
    parser.add_argument("--readme", type=Path, help="local copy of the pinned Andarium README")
    parser.add_argument("--require-original", action="store_true",
                        help="require the original benchmark screenshot checksum")
    args = parser.parse_args()

    try:
        manifest = json.loads((CASE_DIRECTORY / "source.json").read_text(encoding="utf-8"))
        png = args.screenshot.expanduser().read_bytes()
        with Image.open(io.BytesIO(png)) as image:
            if image.format != "PNG":
                raise ValueError("The benchmark screenshot must be a PNG.")
            image.verify()
        if args.require_original and digest(png) != manifest["screenshot.png"]["sha256"]:
            raise ValueError("The screenshot does not match the original benchmark.")
        if args.readme is None:
            with urlopen(manifest["README.md"]["source"], timeout=30) as response:
                readme = response.read()
        else:
            readme = args.readme.expanduser().read_bytes()
        if digest(readme) != manifest["README.md"]["sha256"]:
            raise ValueError("The Andarium README does not match the pinned revision.")
        files = {CASE_DIRECTORY / "README.md": readme, CASE_DIRECTORY / "screenshot.png": png}
        for path, data in files.items():
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"Existing fixture differs: {path}")
        for path, data in files.items():
            if not path.exists():
                with path.open("xb") as file:
                    file.write(data)
            print(f"{path.name}  SHA-256 {digest(data)}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
