"""Render the measured latency breakdown chart from checked-in benchmark JSON files."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT / "docs/latency.svg"

ALGO_FLOOR_MS = 20.0
TARGET_MS = 25.0
MAX_MS = 120.0


def load_measurements():
    def p50(rel_path):
        data = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
        return float(data["delay_ms"]["p50"])

    cable_fast = p50("bench/results/probe-fast.json")
    cable_reg = p50("bench/results/probe-regular.json")
    steady = [
        p50("bench/validation/endurance/steady-delay-0.json"),
        p50("bench/validation/endurance/steady-delay-1.json"),
        p50("bench/validation/endurance/steady-delay-2.json"),
    ]
    return cable_fast, cable_reg, steady


def render():
    cable_fast, cable_reg, steady = load_measurements()
    steady_min = min(steady)
    steady_max = max(steady)

    if not (0 < cable_fast < MAX_MS and 0 < cable_reg < MAX_MS and 0 < steady_max < MAX_MS):
        raise ValueError("Latency values exceed chart axis bounds")

    x0 = 286.0
    scale = 3.9  # 120 ms -> 468 px (x1 = 754)
    x1 = x0 + MAX_MS * scale
    x_target = x0 + TARGET_MS * scale

    def x(ms):
        return round(x0 + ms * scale, 1)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="332" viewBox="0 0 900 332" role="img">',
        "<title>Measured Windows audio latency against the 25 ms target</title>",
        (
            "<desc>DFN3-LL has a 20.0 ms algorithmic floor. VB-CABLE alone measures "
            f"{cable_fast:.1f} ms (fast) and {cable_reg:.1f} ms (default). "
            f"End-to-end live mic to virtual mic measures {steady_min:.1f} to {steady_max:.1f} ms "
            "across three probes during a 30-minute run.</desc>"
        ),
        '<rect width="900" height="332" rx="16" fill="#f6f8fa"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        '<text x="30" y="34" font-size="19" font-weight="700" fill="#122f44">Where the 25 ms latency budget is spent</text>',
        '<text x="870" y="34" font-size="15" text-anchor="end" fill="#496174">Windows 11 · i7-11800H · 48 kHz</text>',
        f'<rect x="{x0:.1f}" y="72" width="{x_target - x0:.1f}" height="186" rx="5" fill="#e0f1ee"/>',
        f'<rect x="{x_target:.1f}" y="72" width="{x1 - x_target:.1f}" height="186" rx="5" fill="#f7eddf"/>',
    ]

    for tick in (0, 50, 75, 100, 120):
        tx = x(tick)
        parts.append(f'<path d="M{tx} 72 V258" fill="none" stroke="#c8d5dc" stroke-dasharray="3 5"/>')

    parts.append(
        f'<path d="M{x_target:.1f} 66 V264" fill="none" stroke="#20394d" stroke-width="2" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'<text x="{x_target:.1f}" y="58" font-size="14" font-weight="700" text-anchor="middle" fill="#20394d">25 ms target</text>'
    )

    rows = [
        (96, "DFN3-LL algorithmic floor", "10 ms frame + 10 ms OLA (excl. compute)", ALGO_FLOOR_MS, "#007064", "#005e54"),
        (142, "VB-CABLE probe (fast)", "no mic, no model · 11 windows", cable_fast, "#a44909", "#8e4005"),
        (188, "VB-CABLE probe (default)", "no mic, no model · 11 windows", cable_reg, "#a44909", "#8e4005"),
    ]
    for cy, title, sub, val, bar_fill, txt_fill in rows:
        parts.append(f'<text x="30" y="{cy}" font-size="15" font-weight="600" fill="#122f44">{title}</text>')
        parts.append(f'<text x="30" y="{cy + 16}" font-size="12" fill="#496174">{sub}</text>')
        bar_w = round(val * scale, 1)
        parts.append(f'<rect x="{x0:.1f}" y="{cy - 10}" width="{bar_w}" height="16" rx="4" fill="{bar_fill}"/>')
        parts.append(
            f'<text x="870" y="{cy + 3}" font-size="15" font-weight="700" text-anchor="end" fill="{txt_fill}">{val:.1f} ms</text>'
        )

    cy4 = 234
    parts.append(f'<text x="30" y="{cy4}" font-size="15" font-weight="600" fill="#122f44">Live mic to virtual mic</text>')
    parts.append(f'<text x="30" y="{cy4 + 16}" font-size="12" fill="#496174">30-min steady · 3 probes × 17 windows</text>')
    parts.append(
        f'<rect x="{x0:.1f}" y="{cy4 - 7}" width="{round(steady_min * scale, 1)}" height="10" rx="3" fill="#d99b6c"/>'
    )
    span_x = x(steady_min)
    span_w = round((steady_max - steady_min) * scale, 1)
    parts.append(f'<rect x="{span_x}" y="{cy4 - 10}" width="{span_w}" height="16" rx="4" fill="#a44909"/>')
    for val in sorted(steady):
        parts.append(f'<circle cx="{x(val)}" cy="{cy4 - 2}" r="5.5" fill="#8e4005" stroke="white" stroke-width="1.8"/>')
    parts.append(
        f'<text x="870" y="{cy4 + 3}" font-size="15" font-weight="700" text-anchor="end" fill="#8e4005">{steady_min:.1f}–{steady_max:.1f} ms</text>'
    )

    for tick in (0, 25, 50, 75, 100, 120):
        tx = x(tick)
        lbl = f"{tick} ms" if tick == 120 else str(tick)
        parts.append(f'<text x="{tx}" y="280" font-size="14" text-anchor="middle" fill="#40596a">{lbl}</text>')

    parts.append(
        '<text x="30" y="312" font-size="13.5" fill="#40596a">Even without a microphone or denoiser, VB-CABLE alone exceeds 25 ms on this host (bench/results/probe-*.json).</text>'
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the tracked SVG chart")
    expected = render()
    if parser.parse_args().check:
        if not FIGURE.exists() or expected != FIGURE.read_text(encoding="utf-8"):
            raise SystemExit("Run python scripts/latency_figure.py to update docs/latency.svg")
        print("docs/latency.svg matches checked-in bench JSON files.")
    else:
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        FIGURE.write_text(expected, encoding="utf-8", newline="\n")
        print(f"Wrote {FIGURE}")


if __name__ == "__main__":
    main()
