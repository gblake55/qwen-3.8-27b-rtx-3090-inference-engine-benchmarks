#!/usr/bin/env python3
"""Draws every chart in the report as SVG (light + dark), from the numbers in results/results.jsonl.

    python3 charts/make_charts.py

Standard library only. Colours follow a colour-blind-checked categorical palette; text never
wears a series colour, bars share one hue, the Ollama baseline is neutral grey.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

THEMES = {
    "light": dict(surface="#fcfcfb", border="#e4e3de", grid="#e9e8e3", text="#0b0b0b", text2="#52514e",
                  muted="#8a8983", bar="#2a78d6", base="#a3a29b", ext="#d2d1ca",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"], tile="#f3f2ee"),
    "dark": dict(surface="#1a1a19", border="#33332f", grid="#2b2b28", text="#f0efec", text2="#c3c2b7",
                 muted="#8f8e86", bar="#3987e5", base="#77766f", ext="#4a4a45",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"], tile="#232321"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
W = 880


# ------------------------------------------------------------------ data
def load():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "results.jsonl"))]
    d = {}
    for r in rows:
        d.setdefault(r["engine"], {}).setdefault(r["test"], []).append(r)
    return d


D = load()


def one(engine, test, key):
    return D[engine][test][-1][key]


OLLAMA_SHORT = round((one("ollama", "short", "tok_s") + one("ollama-recheck", "short", "tok_s")) / 2, 1)

NAMES = {
    "hyperqwen-dflash2": "HyperQwen (DFlash2)",
    "hyperqwen-mtp-8bit": "HyperQwen (MTP, 8-bit KV)",
    "hyperqwen-batch": "HyperQwen (batch mode)",
    "megakernel": "megakernel",
    "megakernel-4slots": "megakernel (4 slots)",
    "ninfer": "NInfer",
    "bonsai-2.5-ternary": "Ternary Bonsai 2.5 *",
    "llama.cpp-stock": "llama.cpp (stock, 4 slots)",
    "ollama": "Ollama (baseline)",
}
# Numbers quoted from the weightsnwonders video (not measured here): stock vLLM on one RTX 3090.
VIDEO_VLLM = dict(short_mtp=61, short_plain=47, prefill=1300, four=133)


# ------------------------------------------------------------------ svg helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def frame(t, h, title, subtitle, body, foot=None):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
           f'font-family="{FONT}" role="img" aria-label="{esc(title)}">',
           f'<rect x="0.5" y="0.5" width="{W-1}" height="{h-1}" rx="12" fill="{t["surface"]}" stroke="{t["border"]}"/>',
           f'<text x="28" y="40" font-size="18" font-weight="600" fill="{t["text"]}">{esc(title)}</text>',
           f'<text x="28" y="62" font-size="13" fill="{t["text2"]}">{esc(subtitle)}</text>']
    out += body
    if foot:
        out.append(f'<text x="28" y="{h-18}" font-size="11.5" fill="{t["muted"]}">{esc(foot)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def fmt(v):
    return f"{v:,.0f}" if v >= 200 else (f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}")


def hbars(t, items, x0, x1, y0, unit, vmax=None, row=38, label_w=210):
    """items: (label, value, kind) with kind in bar|base|ext. Bars grow right from one baseline."""
    vmax = vmax or max(v for _, v, _ in items) * 1.02
    bx = x0 + label_w
    span = x1 - bx - 70
    out = [f'<line x1="{bx}" y1="{y0-6}" x2="{bx}" y2="{y0 + row*len(items) - 8}" stroke="{t["border"]}"/>']
    for i, (label, v, kind) in enumerate(items):
        y = y0 + i * row
        w = max(4, span * v / vmax)
        fill = {"bar": t["bar"], "base": t["base"], "ext": t["ext"]}[kind]
        bold = ' font-weight="600"' if i == 0 else ""
        out.append(f'<text x="{bx-12}" y="{y+14}" font-size="13" text-anchor="end" fill="{t["text"]}"{bold}>{esc(label)}</text>')
        # square at the baseline, 4px rounded data end
        out.append(f'<path d="M{bx},{y} h{w-4:.1f} a4,4 0 0 1 4,4 v12 a4,4 0 0 1 -4,4 h-{w-4:.1f} z" fill="{fill}"/>')
        out.append(f'<text x="{bx+w+8:.1f}" y="{y+14}" font-size="13" font-weight="600" fill="{t["text"]}">{fmt(v)}'
                   f'<tspan font-weight="400" fill="{t["muted"]}"> {unit}</tspan></text>')
    return out


def keyrow(t, y, entries, x=28):
    out = []
    for fill, label in entries:
        out.append(f'<rect x="{x}" y="{y-9}" width="14" height="10" rx="2" fill="{fill}"/>')
        out.append(f'<text x="{x+20}" y="{y}" font-size="12" fill="{t["text2"]}">{esc(label)}</text>')
        x += 34 + int(len(label) * 6.4)
    return out


# ------------------------------------------------------------------ charts
def chart_single(t):
    items = [(NAMES[e], one(e, "short", "tok_s"), "bar") for e in
             ["hyperqwen-dflash2", "bonsai-2.5-ternary", "hyperqwen-mtp-8bit", "megakernel", "ninfer", "llama.cpp-stock"]]
    items.append((NAMES["ollama"], OLLAMA_SHORT, "base"))
    items.append(("Stock vLLM + MTP (video) †", VIDEO_VLLM["short_mtp"], "ext"))
    items.append((NAMES["hyperqwen-batch"], one("hyperqwen-batch", "short", "tok_s"), "bar"))
    items.sort(key=lambda x: -x[1])
    h = 96 + 38 * len(items) + 62
    body = hbars(t, items, 28, W - 28, 92, "tok/s")
    body += keyrow(t, h - 44, [(t["bar"], "measured here"), (t["base"], "Ollama baseline"),
                               (t["ext"], "† quoted from the weightsnwonders video, not measured here")])
    return frame(t, h, "One chat at a time: output speed",
                 "Tokens per second on short prompts, mean of 4 runs, 400-token answers. Higher is better.",
                 body, "* Ternary Bonsai is a 1.76-bit re-quantisation of the model; every other row runs a 4-bit build.")


def chart_long(t):
    es = ["ninfer", "megakernel", "llama.cpp-stock", "ollama", "hyperqwen-dflash2", "bonsai-2.5-ternary", "hyperqwen-mtp-8bit"]
    items = [(NAMES[e], one(e, "long", "prefill_tok_s"), "base" if e == "ollama" else "bar") for e in es]
    items.append(("Stock vLLM (video) †", VIDEO_VLLM["prefill"], "ext"))
    items.sort(key=lambda x: -x[1])
    h = 96 + 38 * len(items) + 62
    body = hbars(t, items, 28, W - 28, 92, "tok/s")
    body += keyrow(t, h - 44, [(t["bar"], "measured here"), (t["base"], "Ollama baseline"),
                               (t["ext"], "† quoted from the video, not measured here")])
    return frame(t, h, "Reading a long prompt: prompt-processing speed",
                 "Tokens per second while ingesting a cold 21,136-token prompt. Higher is better.", body,
                 "Speed = prompt tokens / time to first token, so it includes each engine's request overhead.")


def chart_ttft(t):
    es = ["ninfer", "megakernel", "llama.cpp-stock", "ollama", "hyperqwen-dflash2", "bonsai-2.5-ternary", "hyperqwen-mtp-8bit"]
    items = sorted([(NAMES[e], one(e, "long", "ttft_s"), "base" if e == "ollama" else "bar") for e in es], key=lambda x: x[1])
    h = 96 + 38 * len(items) + 12
    body = hbars(t, items, 28, W - 28, 92, "s", vmax=20)
    return frame(t, h, "Reading a long prompt: the wait you actually feel",
                 "Seconds until the first token after sending a cold 21,136-token prompt. Lower is better.", body)


def chart_deep(t):
    es = ["bonsai-2.5-ternary", "ninfer", "hyperqwen-dflash2", "megakernel", "hyperqwen-mtp-8bit", "ollama", "llama.cpp-stock"]
    items = sorted([(NAMES[e], one(e, "long", "decode_tok_s"), "base" if e == "ollama" else "bar") for e in es], key=lambda x: -x[1])
    h = 96 + 38 * len(items) + 40
    body = hbars(t, items, 28, W - 28, 92, "tok/s")
    return frame(t, h, "Writing with 21k tokens already in context",
                 "Output tokens per second after the long prompt has been read. Higher is better.", body,
                 "* Ternary Bonsai is a 1.76-bit re-quantisation of the model; every other row runs a 4-bit build.")


def chart_concurrency(t):
    xs = [1, 4, 8, 32, 64]
    series = [
        ("HyperQwen (batch mode)", [one("hyperqwen-batch", "short", "tok_s")] + [one("hyperqwen-batch", f"parallel{n}", "total_tok_s") for n in (4, 8, 32, 64)]),
        ("HyperQwen (MTP, 8-bit KV)", [one("hyperqwen-mtp-8bit", "short", "tok_s")] + [one("hyperqwen-mtp-8bit", f"parallel{n}", "total_tok_s") for n in (4, 8, 32)]),
        ("megakernel (4 slots)", [None] + [one("megakernel-4slots", f"parallel{n}", "total_tok_s") for n in (4, 8, 32)]),
        ("llama.cpp (stock, 4 slots)", [one("llama.cpp-stock", "short", "tok_s")] + [one("llama.cpp-stock", f"parallel{n}", "total_tok_s") for n in (4, 8, 32)]),
        ("Ollama (baseline)", [OLLAMA_SHORT, one("ollama-recheck", "parallel4", "total_tok_s"), one("ollama", "parallel8", "total_tok_s"), one("ollama", "parallel32", "total_tok_s")]),
    ]
    h = 560
    px0, px1, py0, py1 = 78, W - 232, 150, h - 96
    ymax = 1000
    X = lambda i: px0 + (px1 - px0) * i / (len(xs) - 1)
    Y = lambda v: py1 - (py1 - py0) * v / ymax
    body = []
    for i, (name, _) in enumerate(series):  # legend, two rows of three
        lx, ly = 28 + (i % 3) * 230, 88 + (i // 3) * 20
        body.append(f'<rect x="{lx}" y="{ly-7}" width="14" height="4" rx="2" fill="{t["series"][i]}"/>')
        body.append(f'<text x="{lx+20}" y="{ly}" font-size="12" fill="{t["text2"]}">{esc(name)}</text>')
    for v in (0, 250, 500, 750, 1000):
        body.append(f'<line x1="{px0}" y1="{Y(v):.1f}" x2="{px1}" y2="{Y(v):.1f}" stroke="{t["grid"]}"/>')
        body.append(f'<text x="{px0-10}" y="{Y(v)+4:.1f}" font-size="12" text-anchor="end" fill="{t["muted"]}">{v:,}</text>')
    for i, x in enumerate(xs):
        body.append(f'<text x="{X(i):.1f}" y="{py1+22}" font-size="12" text-anchor="middle" fill="{t["muted"]}">{x}</text>')
    body.append(f'<text x="{(px0+px1)/2:.0f}" y="{py1+46}" font-size="12" text-anchor="middle" fill="{t["text2"]}">requests sent at the same moment</text>')
    body.append(f'<text x="{px0-10}" y="{py0-12}" font-size="12" text-anchor="end" fill="{t["text2"]}">tok/s</text>')
    for i, (name, vals) in enumerate(series):
        c = t["series"][i]
        pts = [(X(j), Y(v)) for j, v in enumerate(vals) if v is not None]
        body.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
                    f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for x, y in pts:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{c}" stroke="{t["surface"]}" stroke-width="2"/>')
        ex, ey = pts[-1]
        last = [v for v in vals if v is not None][-1]
        body.append(f'<text x="{ex+12:.1f}" y="{ey+4:.1f}" font-size="12.5" fill="{t["text"]}"><tspan font-weight="600">{fmt(last)}</tspan>'
                    f'<tspan fill="{t["text2"]}">  {esc(name.split(" (")[0] + (" batch" if "batch" in name else " MTP" if "MTP" in name else ""))}</tspan></text>')
    return frame(t, h, "Many requests at once: total throughput",
                 "Combined tokens per second across all in-flight requests (300-token answers). Higher is better.", body,
                 "Horizontal positions are evenly spaced, not to scale. megakernel's 4-slot mode has no single-chat run.")


def chart_hero(t):
    h = 250
    best1 = one("hyperqwen-dflash2", "short", "tok_s")
    tiles = [
        (f"{best1 / OLLAMA_SHORT:.1f}×", "faster single chat", f"HyperQwen {best1:.0f} vs Ollama {OLLAMA_SHORT:.0f} tok/s"),
        (f"{one('hyperqwen-batch', 'parallel64', 'total_tok_s'):,.0f}", "tok/s at 64 parallel", "HyperQwen batch mode, one 24 GB card"),
        (f"{one('ninfer', 'long', 'prefill_tok_s') / one('ollama', 'long', 'prefill_tok_s'):.1f}×", "faster prompt reading",
         f"NInfer {one('ninfer', 'long', 'prefill_tok_s'):,.0f} vs Ollama {one('ollama', 'long', 'prefill_tok_s'):,.0f} tok/s"),
    ]
    body = []
    tw = (W - 56 - 32) / 3
    for i, (big, label, sub) in enumerate(tiles):
        x = 28 + i * (tw + 16)
        body.append(f'<rect x="{x:.0f}" y="88" width="{tw:.0f}" height="134" rx="10" fill="{t["tile"]}"/>')
        body.append(f'<text x="{x+20:.0f}" y="138" font-size="44" font-weight="700" fill="{t["text"]}">{esc(big)}</text>')
        body.append(f'<text x="{x+20:.0f}" y="168" font-size="15" font-weight="600" fill="{t["text"]}">{esc(label)}</text>')
        body.append(f'<text x="{x+20:.0f}" y="194" font-size="12" fill="{t["text2"]}">{esc(sub)}</text>')
    return frame(t, h, "Qwen3.8-27B on one RTX 3090: how far past Ollama can you go?",
                 "Six engines, nine setups, one 24 GB card at its stock 350 W limit, the same test script for all.", body)


CHARTS = {"hero": chart_hero, "single-chat": chart_single, "concurrency": chart_concurrency,
          "prompt-reading": chart_long, "first-token": chart_ttft, "deep-context": chart_deep}

if __name__ == "__main__":
    for name, fn in CHARTS.items():
        for mode, t in THEMES.items():
            path = os.path.join(HERE, f"{name}-{mode}.svg")
            open(path, "w").write(fn(t))
            print("wrote", os.path.relpath(path, ROOT))
