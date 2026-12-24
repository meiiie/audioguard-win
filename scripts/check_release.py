"""Check the public source distribution in a Git checkout or clean archive."""

import csv
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", "target", "assets", "dist", "runs"}

FORBIDDEN_PREFIXES = (
    "docs/paper/",
    "AESFile/",
    ".agents/",
    "bench/phase",
    "bench/experiments/",
    "runs/",
    "assets/",
    "dist/",
)

FORBIDDEN_FILES = {
    "AGENTS.md",
    "CLAUDE.md",
    "src/AGENTS.md",
    "decisions.tsv",
    "TestP47Live.cmd",
    "docs/patents.md",
    "docs/research.md",
    "docs/bai18-trinhbay.pptx",
}

ALLOWED_EXTERNAL_PREFIXES = (
    "https://github.com/",
    "https://raw.githubusercontent.com/",
    "https://rustup.rs/",
    "https://vb-audio.com/",
    "https://sourceforge.net/",
    "https://huggingface.co/",
    "https://creativecommons.org/",
    "https://commons.wikimedia.org/",
    "https://onnxruntime.ai/",
)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def tracked_files():
    if (ROOT / ".git").exists():
        data = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        return sorted(f for f in data.decode("utf-8").rstrip("\0").split("\0") if f)
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*")
        if p.is_file() and not SKIP.intersection(p.relative_to(ROOT).parts)
    )


def github_slug(heading):
    text = unicodedata.normalize("NFC", heading.strip().lower())
    out = []
    for ch in text:
        if ch.isalnum() or ch in (" ", "-", "_"):
            out.append(ch)
    return re.sub(r" ", "-", "".join(out))


def check_links(path, text, known):
    links = re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', text)
    for markdown, html in links:
        url = (markdown or html).strip()
        if url.startswith(("http://", "https://")):
            require(
                url.startswith(ALLOWED_EXTERNAL_PREFIXES),
                f"Unexpected external URL in {path.relative_to(ROOT).as_posix()}: {url}",
            )
            continue
        dest, _, anchor = url.partition("#")
        target = (path.parent / dest).resolve() if dest else path.resolve()
        require(target.is_relative_to(ROOT), f"Link escapes repo root in {path.name}: {url}")
        rel = target.relative_to(ROOT).as_posix()
        require(rel in known, f"Broken local link in {path.relative_to(ROOT).as_posix()}: {url} -> {rel}")
        if anchor:
            headings = re.findall(r"^#+\s+(.+)$", target.read_text(encoding="utf-8"), re.MULTILINE)
            slugs = {github_slug(h) for h in headings}
            require(anchor in slugs, f"Missing heading anchor #{anchor} in {rel} (from {path.name}); have {sorted(slugs)}")


def check_svg():
    allowed = {"svg", "title", "desc", "rect", "g", "text", "path", "polyline", "circle"}
    svg_path = ROOT / "docs/latency.svg"
    require(svg_path.is_file(), "Missing docs/latency.svg")
    for node in ElementTree.parse(svg_path).iter():
        tag = node.tag.rsplit("}", 1)[-1]
        require(tag in allowed, f"Unexpected SVG element: {tag}")
        for key, value in node.attrib.items():
            require(
                not key.lower().startswith("on")
                and "href" not in key.lower()
                and "url(" not in value.lower(),
                f"Unexpected SVG attribute: {key}={value}",
            )


def check_results_csv(known):
    csv_path = ROOT / "results/bai18_summary.csv"
    require(csv_path.is_file(), "Missing results/bai18_summary.csv")
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    require(len(rows) == 13, f"Expected 13 rows in results/bai18_summary.csv, found {len(rows)}")
    for row in rows:
        ev = row["evidence_file"]
        require(ev in known, f"Missing evidence file listed in CSV: {ev}")
        json.loads((ROOT / ev).read_text(encoding="utf-8"))
    # Spot-check critical measured values against checked-in JSON records
    steady = json.loads((ROOT / "bench/validation/endurance/steady.json").read_text(encoding="utf-8"))
    require(steady["render"]["underruns"] == 0, "Expected 0 underruns in steady.json")
    probe_fast = json.loads((ROOT / "bench/results/probe-fast.json").read_text(encoding="utf-8"))
    require(abs(float(probe_fast["delay_ms"]["p50"]) - 64.34) < 0.02, "probe-fast.json p50 mismatch")


def parse_cargo_package():
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m_pkg = re.search(r"(?ms)^\[package\]\s*(.*?)(?:^\[|\Z)", text)
    require(m_pkg is not None, "Missing [package] section in Cargo.toml")
    pkg = {}
    for line in m_pkg.group(1).splitlines():
        m = re.match(r'^([a-zA-Z0-9_-]+)\s*=\s*"([^"]+)"', line.strip())
        if m:
            pkg[m.group(1)] = m.group(2)
    return pkg


def main():
    actual = tracked_files()
    known = set(actual)
    require(len(actual) > 0, "No tracked files found")

    for name in actual:
        require(
            not any(name.startswith(p) for p in FORBIDDEN_PREFIXES),
            f"Forbidden internal/research path in public distribution: {name}",
        )
        require(name not in FORBIDDEN_FILES, f"Forbidden internal file in public distribution: {name}")
        require(not name.endswith((".html", ".pptx", ".pdf", ".onnx", ".pt", ".wav", ".dll", ".exe")),
                f"Unexpected binary/generated artifact in public source tree: {name}")

        path = ROOT / name
        require(
            path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),
            f"Unexpected non-regular file or symlink: {name}",
        )
        require(path.stat().st_size < 500_000, f"File exceeds 500 KB limit: {name} ({path.stat().st_size} bytes)")

        if name == "vst/src/dsp/micro_sed_weights.bin":
            raw = path.read_bytes()
            require(raw[:4] == b"AGMS" and len(raw) == 26_704, f"Unexpected MicroSED binary header/size: {name}")
            continue

        text = path.read_text(encoding="utf-8")
        require("\0" not in text, f"Null byte found in {name}")
        require(
            not re.search(
                r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|[A-Za-z]:[\\/]Users[\\/](?!Public\b)|"
                r"-----BEGIN [^-\n]*PRIVATE KEY|(?:gh[pousr]_|github_pat_|KGAT_)[A-Za-z0-9_]{16,}",
                text,
            ),
            f"Inspect {name} for sensitive information or local user paths",
        )
        if path.suffix == ".md":
            check_links(path, text, known)
        if path.suffix == ".py":
            compile(text, name, "exec")

    pkg = parse_cargo_package()
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    require(
        pkg.get("license") == "Apache-2.0"
        and "license: Apache-2.0" in citation
        and "Apache License" in license_text
        and "Version 2.0" in license_text,
        "Inconsistent license metadata across Cargo.toml, CITATION.cff, and LICENSE",
    )
    for cargo_key, cff_key in (("version", "version"), ("repository", "repository-code")):
        val = pkg.get(cargo_key)
        require(val is not None and f'{cff_key}: "{val}"' in citation, f"Check {cff_key} in CITATION.cff vs Cargo.toml")

    check_svg()
    check_results_csv(known)
    print(f"Checked {len(actual)} files, local links, SVG chart, metadata, and 13 summary rows.")


if __name__ == "__main__":
    main()
