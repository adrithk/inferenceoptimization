"""Render the public round trace without a plotting dependency."""

from pathlib import Path
import json
import statistics

ROOT = Path(__file__).resolve().parents[1] / "evidence/m5"
data = json.loads((ROOT / "timeline.json").read_text())
rows = [r for r in data["passes"] if not r["split"]]
row = next(r for r in rows if r["mode"] == "linear4")
bins = [[] for _ in range(8)]
pos = 1
last = 0
for n, t in row["rounds"]:
    bins[pos // 32].append((n, t - last))
    pos += n
    last = t
assert pos == 256
svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="448" viewBox="0 0 960 448" role="img" aria-labelledby="title desc">
<title id="title">Linear width 4 on a 256-token response</title>
<desc id="desc">The first block averaged 2.82 tokens per round. Later rounds averaged 1.84. Round duration stayed close to 86 milliseconds.</desc>
<rect width="960" height="448" fill="#111d29" rx="16"/>
<g fill="#eef4fc" font-family="system-ui, sans-serif">
<text x="36" y="38" font-size="13" font-weight="700" fill="#70dcca" letter-spacing="1.6">INKBENCH  /  M5 AIR  /  LINEAR WIDTH 4</text>
<text x="36" y="82" font-size="30" font-weight="650">Fewer tokens per round after the first 32</text>
<text x="36" y="113" font-size="16" fill="#bccada">One diagnostic replay on the 8-core GPU. Each column groups rounds by their starting token.</text>
<text x="36" y="185" font-size="15">Tokens</text>
<text x="36" y="206" font-size="15">per round</text>
<text x="36" y="312" font-size="15">Round time</text>
<text x="36" y="359" font-size="15" fill="#bccada">Token range</text>
<path d="M36 274H924 M36 331H924 M36 382H924" stroke="#405162"/>
<g text-anchor="middle" font-size="15">"""
]
for i, group in enumerate(bins):
    x = 187 + 98 * i
    avg = statistics.mean(n for n, _ in group)
    ms = 1000 * statistics.mean(t for _, t in group)
    h = avg * 41
    color = "#70dcca" if not i else "#89b9ed"
    svg.extend(
        [
            f'<rect x="{x - 31}" y="{274 - h:.1f}" width="62" height="{h:.1f}" rx="4" fill="{color}"/>',
            f'<text x="{x}" y="{301 - h:.1f}" font-weight="700" fill="#111d29">{avg:.2f}</text>',
            f'<text x="{x}" y="312">{ms:.1f} ms</text>',
            f'<text x="{x}" y="359" fill="#bccada">{max(i * 32 + 1, 2)}–{32 * i + 32}</text>',
        ]
    )
svg.append(
    '</g><text x="36" y="414" font-size="14" fill="#bccada">First token excluded. VM flags were present. Output first differs from serial at token 186.</text></g></svg>'
)
(ROOT / "rounds.svg").write_text("\n".join(svg) + "\n")
