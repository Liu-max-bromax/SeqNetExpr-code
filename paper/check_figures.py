"""Check an existing SVG export against the approved artwork without publishing it."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from seqnetexpr.reproduce import CONFIG


def digest(file):
    """Ignore only timestamp, generated identifier names and equivalent physical units."""
    root = ET.parse(file).getroot()
    for dim in ("width", "height"):
        value = root.get(dim, "")
        # The S10 source uses unitless SVG coordinates. Keep them unconverted.
        if re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value):
            continue
        if not re.fullmatch(r"[\d.]+(?:pt|mm)", value):
            raise ValueError(f"Unexpected size {value}")
        points = float(value[:-2]) * (72 / 25.4 if value.endswith("mm") else 1)
        root.set(dim, f"{points:.5f}pt")
    ids = {item.get("id"): f"item{i}" for i, item in enumerate(root.iter()) if "id" in item.attrib}
    for elem in root.iter():
        if elem.tag == "{http://purl.org/dc/elements/1.1/}date":
            elem.text = ""
        for attr, value in elem.attrib.items():
            if attr == "id":
                elem.set(attr, ids[value])
            elif attr.endswith("href") and value.startswith("#"):
                elem.set(attr, "#" + ids.get(value[1:], value[1:]))
            elif "url(#" in value:
                elem.set(attr, re.sub(r"url\(#([^)]+)\)",
                                      lambda m: "url(#" + ids.get(m[1], m[1]) + ")", value))
    return hashlib.sha256(ET.tostring(root, encoding="utf-8")).hexdigest()


def main():
    refs = json.loads((CONFIG / "figures.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=refs)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if digest(args.file) != refs[args.figure]["normalized_svg_sha256"]:
        raise SystemExit("SVG differs. Check source tables, fonts, plotting versions and artwork.")
    print(args.figure, "matches the archived SVG after normalization")


if __name__ == "__main__":
    main()
