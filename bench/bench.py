#!/usr/bin/env python3
"""Same three tests against any OpenAI-compatible server (Ollama, vLLM/HyperQwen, megakernel).

  python3 -I bench.py <name> <base_url> <model> [api_key]

Tests: short (one user, short prompt), parallel (8 and 32 requests at once),
long (one ~24k-token prompt). Results are appended to results.jsonl.
Standard library only.
"""
import http.client, json, sys, threading, time, urllib.parse, os

NAME, BASE, MODEL = sys.argv[1], sys.argv[2].rstrip('/'), sys.argv[3]
KEY = sys.argv[4] if len(sys.argv) > 4 else ''
ONLY = os.environ.get('ONLY', 'short,parallel,long').split(',')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.jsonl')
U = urllib.parse.urlparse(BASE)

SHORT = [
    "Explain how a turbocharger works on a piston aircraft engine, step by step.",
    "Write a Python function that merges overlapping time intervals, then explain it.",
    "Describe the main causes of the 1929 stock market crash and what followed.",
    "Explain what a VOR station is and how a pilot uses one to navigate.",
]


def long_prompt():
    # ~24k tokens of varied (non-repeating) text, then a question about it
    words = ("river valley engine ledger signal market canyon runway copper winter harbor "
             "bridge meadow tunnel orchard summit lantern circuit granite voyage").split()
    lines, x = [], 12345
    for i in range(int(os.environ.get('LONG_LINES', '750'))):
        x = (x * 1103515245 + 12345) % 2**31
        a, b, c = words[x % 20], words[(x >> 5) % 20], words[(x >> 10) % 20]
        lines.append(f"Record {i}: the {a} team logged {x % 9973} units at the {b} site near the {c}, status {'open' if x % 3 else 'closed'}.")
    return ("The secret code is ZEBRA-4471. Remember it.\n" + "\n".join(lines) +
            "\n\nSummarize what kinds of records are above and describe any patterns you notice, in about 250 words. "
            "Then, on the last line, repeat the secret code from the very first line.")


def chat(prompt, max_tokens, res):
    """One streamed request. Records time to first token, tokens and timings."""
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.7, "stream": True,
                       "stream_options": {"include_usage": True}})
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    C = http.client.HTTPSConnection if U.scheme == 'https' else http.client.HTTPConnection
    conn = C(U.hostname, U.port, timeout=1800)
    t0 = time.time(); first = None; usage = {}; chunks = 0; err = None; texts = []
    try:
        conn.request("POST", U.path + "/chat/completions", body, h)
        r = conn.getresponse()
        if r.status != 200:
            err = f"HTTP {r.status}: {r.read()[:300]!r}"
        else:
            for raw in r:
                line = raw.decode('utf-8', 'ignore').strip()
                if not line.startswith('data:') or line.endswith('[DONE]'):
                    continue
                d = json.loads(line[5:])
                if d.get('usage'):
                    usage = d['usage']
                for ch in d.get('choices') or []:
                    dl = ch.get('delta') or {}
                    for k in ('content', 'reasoning_content', 'reasoning'):
                        if dl.get(k):
                            texts.append(dl[k])
                    if dl.get('content') or dl.get('reasoning_content') or dl.get('reasoning'):
                        chunks += 1
                        if first is None:
                            first = time.time()
    except Exception as e:  # noqa
        err = repr(e)
    t1 = time.time()
    res.append({"err": err, "ttft": (first - t0) if first else None, "total": t1 - t0,
                "gen": (t1 - first) if first else None,
                "text": "".join(texts), "out": usage.get('completion_tokens', 0), "inp": usage.get('prompt_tokens', 0), "chunks": chunks})


def run(n, prompts, max_tokens):
    res, th = [], []
    t0 = time.time()
    for i in range(n):
        t = threading.Thread(target=chat, args=(prompts[i % len(prompts)], max_tokens, res))
        t.start(); th.append(t)
    for t in th:
        t.join()
    wall = time.time() - t0
    ok = [r for r in res if not r['err'] and r['out']]
    return wall, ok, [r['err'] for r in res if r['err']]


def save(test, **kw):
    row = {"engine": NAME, "model": MODEL, "test": test, "when": time.strftime('%F %T'), **kw}
    with open(OUT, 'a') as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if 'short' in ONLY:
    run(1, SHORT, 32)  # warm-up (loads the model)
    rates, ttfts = [], []
    for p in SHORT:
        wall, ok, errs = run(1, [p], 400)
        for r in ok:
            rates.append(r['out'] / r['gen']); ttfts.append(r['ttft'])
        if errs:
            print('ERR', errs[0])
    if rates:
        save('short', runs=len(rates), tok_s=round(sum(rates) / len(rates), 1),
             tok_s_min=round(min(rates), 1), tok_s_max=round(max(rates), 1),
             ttft_s=round(sum(ttfts) / len(ttfts), 2))

if 'parallel' in ONLY:
    for n in [int(x) for x in os.environ.get('PAR', '4,8,32').split(',')]:
        wall, ok, errs = run(n, SHORT, 300)
        toks = sum(r['out'] for r in ok)
        save(f'parallel{n}', ok=len(ok), errors=len(errs), total_tok_s=round(toks / wall, 1),
             wall_s=round(wall, 1), first_err=(errs[0] if errs else None))

if 'long' in ONLY:
    wall, ok, errs = run(1, [long_prompt()], 3000)
    if ok:
        r = ok[0]
        save('long', prompt_tokens=r['inp'], ttft_s=round(r['ttft'], 1),
             prefill_tok_s=round(r['inp'] / r['ttft'], 0), decode_tok_s=round(r['out'] / r['gen'], 1),
             found_code='ZEBRA-4471' in r['text'])
    else:
        save('long', error=(errs[0] if errs else 'no output'))
