"""Rebuild the checkpoint figure and the additive VM timing chart."""

import argparse
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "phase2"
PALETTE = (
    ("voice", "Voice", "#295482"),
    ("context", "Collect audio", "#76b4d8"),
    ("slot", "GPU wait", "#e5b16b"),
    ("render", "Render", "#137463"),
    ("overhead", "Encode¹", "#90c599"),
    ("hold", "Before send", "#7b5c93"),
    ("queue", "In player", "#bea9d1"),
    ("leading", "Silence", "#89939c"),
)


def figure(rows):
    drawing = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 672" role="img" aria-labelledby="title desc">
  <title id="title">Interruptible publication and VM response time</title>
  <desc id="desc">The player keeps its 16 sent frames. The renderer restores the matching checkpoint and can replace later unsent listening frames. Bars below show the mean time to the first audible response on two replays.</desc>
  <defs>
    <style>
      text { font-family: 'Segoe UI', Arial, sans-serif; font-size: 17px; fill: #182f41 }
      .h { font-weight: 700; font-size: 23px }
      .bold { font-weight: 650 }
      .fine { font-size: 16px; fill: #496174 }
      .green { fill: #075949; font-weight: 650 }
      .num { font-variant-numeric: tabular-nums; font-weight: 650 }
      .mid { text-anchor: middle }
    </style>
    <marker id="arrow" viewBox="0 0 8 8" markerWidth="7" markerHeight="7" refX="7" refY="4" orient="auto">
      <path d="M0 0L8 4 0 8Z" fill="#137463"/>
    </marker>
  </defs>
  <rect width="1080" height="672" fill="white"/>
  <g id="checkpoint">
    <text x="28" y="39" class="h">(a)  Only unsent listening frames can change</text>
    <text x="204" y="85" class="bold mid">Already sent</text>
    <text x="737" y="85" class="bold mid">Still on the server</text>
    <rect x="30" y="103" width="347" height="52" rx="6" fill="#dfebf4" stroke="#5a88a6"/>
    <text x="204" y="135" class="mid">16 listening frames · 640 ms</text>
    <path d="M377 129 H469" stroke="#466278" stroke-width="2"/>
    <path d="M423 64 V249" stroke="#466278" stroke-dasharray="5 6"/>
    <circle cx="423" cy="129" r="7" fill="#183956"/>
    <rect x="470" y="103" width="580" height="52" rx="6" fill="#f4f5f6" stroke="#858e97" stroke-dasharray="6 4"/>
    <text x="760" y="135" class="mid">Keep the listening frames if the new render misses its deadline</text>
    <text x="29" y="196" class="bold">Checkpoint after frame 16</text>
    <text x="29" y="222" class="fine">Sampler state, PCM, latents and attention</text>
    <text x="29" y="244" class="fine">keys and values for each denoising step</text>
    <path d="M423 136 V197 Q423 213 440 213 H464" fill="none" stroke="#137463" stroke-width="2.5" marker-end="url(#arrow)"/>
    <rect x="470" y="176" width="580" height="74" rx="6" fill="#e2f4ec" stroke="#137463" stroke-width="1.5"/>
    <text x="760" y="205" class="green mid">Restore the checkpoint and render speech</text>
    <text x="760" y="230" class="mid">Read 16 + 7 ticks. Send 16 frames with their matching audio.</text>
  </g>
  <path d="M28 280 H1052" stroke="#b6c5ce"/>
  <g id="timing">
    <text x="28" y="320" class="h">(b)  Mean time from question end to the first audible reply on the VM</text>"""
    ]
    for pos, (_, title, color) in zip(
        (30, 130, 288, 412, 522, 631, 781, 913), PALETTE, strict=True
    ):
        drawing.append(
            f'    <rect x="{pos}" y="349" width="15" height="15" fill="{color}"/>'
        )
        drawing.append(f'    <text x="{pos + 22}" y="362" class="fine">{title}</text>')
    origin, scale = 255, 0.144
    for s in range(6):
        x = origin + int(1000 * s * scale)
        drawing.append(f'    <path d="M{x} 387 V566" stroke="#d7dfe4"/>')
        drawing.append(f'    <text x="{x}" y="590" class="fine mid">{s} s</text>')
    for idx, (case, name, count) in enumerate(
        [("math", "Arithmetic", 32), ("answer", "Sunset", 20)]
    ):
        y = 394 + idx * 96
        drawing.append(f'    <text x="28" y="{y + 24}" class="bold">{name}</text>')
        drawing.append(
            f'    <text x="28" y="{y + 48}" class="fine">{count} starts</text>'
        )
        for k, (mode, label) in enumerate([("two", "32 + 7"), ("stream7", "16 + 7")]):
            items = [
                r
                for r in rows
                if r["case"] == case and r["mode"] == mode and r["panel"] == "main"
            ]
            if len(items) != count or any(int(r["partitioned"]) != 1 for r in items):
                raise ValueError("Incomplete evidence for figure")
            v = y + k * 38
            drawing.append(
                f'    <text x="230" y="{v + 20}" text-anchor="end">{label}</text>'
            )
            total = 0.0
            for field, caption, color in PALETTE:
                ms = mean(float(r[field]) for r in items)
                drawing.append(
                    f'    <rect x="{origin + total * scale:.2f}" y="{v}" width="{ms * scale:.2f}" height="28" fill="{color}">'
                    f"<title>{caption} · {ms:.0f} ms</title></rect>"
                )
                total += ms
            if abs(total - mean(float(r["delay"]) for r in items)) > 0.1:
                raise ValueError("Invalid timing breakdown")
            drawing.append(
                f'    <text x="{origin + total * scale + 12:.2f}" y="{v + 20}" class="num">{total / 1000:.2f} s</text>'
            )
    drawing.append("""    <text x="28" y="625" class="fine">Each question uses one fixed voice recording. Bars average over start positions. The phone path is excluded.</text>
    <text x="28" y="650" class="fine">¹ Encode includes dispatch and frame analysis. Before send includes time held for possible replacement.</text>
  </g>
</svg>""")
    return "\n".join(drawing) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT)
    folder = parser.parse_args().evidence
    with (folder / "replies.csv").open(newline="", encoding="utf-8") as src:
        svg = figure(list(csv.DictReader(src)))
    (folder / "timing.svg").write_text(svg, encoding="utf-8", newline="\n")
