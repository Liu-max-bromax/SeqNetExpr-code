"""Validate version records or compare the active environment without loading a model."""
import argparse
from importlib import metadata
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("main", "comparisons", "interpretation", "combined", "plantcad2", "caduceus")
BINARY = {
    "plantcad2": {"mamba-ssm": "2.2.6.post3", "causal-conv1d": "1.7.0"},
    "caduceus": {"mamba-ssm": "2.2.5"},
}


def pins(path):
    entries = {}
    for line in (ROOT / path).read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, version = line.split("==")
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in entries or not version:
            raise ValueError(f"Invalid or duplicate requirement in {path}: {line}")
        entries[key] = version
    return entries


def requirements(profile):
    deps = pins("requirements-research.txt")
    for group in ("comparisons", "interpretation"):
        if profile in (group, "combined"):
            extra = pins(f"requirements-{group}.txt")
            if any(k in deps and deps[k] != v for k, v in extra.items()):
                raise ValueError("Incompatible direct pins")
            deps.update(extra)
    deps.update(BINARY.get(profile, {}))
    return deps


def check_records():
    for tag, profile in (("main", "main"), ("extra", "combined")):
        frozen = pins(f"environments/{tag}-linux-cu124.txt")
        direct = requirements(profile)
        if not direct.items() <= frozen.items():
            raise ValueError(f"Archive and direct requirements differ: {direct.items() - frozen.items()}")
        print(f"{tag}: {len(direct)} direct pins matched {len(frozen)} installed versions")


def mismatches(expected, lookup=metadata.version):
    for name, required in sorted(expected.items()):
        try:
            actual = lookup(name)
        except metadata.PackageNotFoundError:
            actual = "missing"
        # Binary suffixes are checked by the optional runtime check.
        if actual.split("+", 1)[0] != required:
            yield f"{name}: expected {required}, found {actual}"


def check_binary(profile):
    import importlib
    torch = importlib.import_module("torch")
    cuda = "12.6" if profile == "caduceus" else "12.4"
    if torch.version.cuda != cuda:
        raise ValueError(f"Expected CUDA build {cuda}, found {torch.version.cuda}")
    if profile in BINARY:
        importlib.import_module("selective_scan_cuda")
        if profile == "plantcad2":
            importlib.import_module("causal_conv1d_cuda")
    print("CUDA build and requested extension imports verified. No device test performed.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, default="main")
    p.add_argument("--snapshot", action="store_true", help="Compare the recorded Linux packages, including transitive ones")
    check = p.add_mutually_exclusive_group()
    check.add_argument("--records-only", action="store_true", help="Validate the two manifests without probing installed packages")
    check.add_argument("--binary", action="store_true", help="Also import torch and the requested compiled extensions")
    args = p.parse_args(argv)
    check_records()
    if args.records_only:
        return
    if args.snapshot and args.profile not in ("main", "combined"):
        p.error("Recorded package sets are available only for main and combined")
    target = requirements(args.profile)
    if args.snapshot:
        tag = "main" if args.profile == "main" else "extra"
        target = pins(f"environments/{tag}-linux-cu124.txt")
    issues = list(mismatches(target))
    if sys.version_info[:2] != (3, 12):
        issues.append("Reference Python is 3.12.3")
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"{args.profile}: {len(target)} package versions match (public version numbers)")
    if args.binary:
        check_binary(args.profile)


if __name__ == "__main__":
    main()
