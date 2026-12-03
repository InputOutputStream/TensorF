#!/usr/bin/env python3
"""Recalibrate ScoreCard anchors from fleet data (SCORING.md, section 6).
For every metric id, anchors become the fleet's p10 (score 0) and p95 (score 10), on the metric's own scale.
Prints a JSON diff against the anchors the clients used; nothing is changed automatically.
Usage: calibrate_anchors.py profiles.sqlite [min_samples=30]"""
import json, math, sqlite3, sys
from collections import defaultdict

def pct(v, p):
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

db = sqlite3.connect(sys.argv[1]); min_n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
vals, used = defaultdict(list), {}
for (doc,) in db.execute("SELECT doc FROM profiles"):
    for c in json.loads(doc).get("scorecard", {}).get("classes", []):
        for m in c.get("metrics", []):
            if "value" in m and m.get("confidence") == "measured":
                vals[(c["name"], m["id"])].append(m["value"]); used[(c["name"], m["id"])] = (m["lo"], m["hi"], m["scale"])
out = {}
for key, v in sorted(vals.items()):
    lo, hi, scale = used[key]
    if len(v) < min_n:
        out[f"{key[0]}.{key[1]}"] = {"n": len(v), "status": f"need >= {min_n} samples"}; continue
    inverse = scale == "log-inv" or hi < lo
    a, b = (pct(v, .95), pct(v, .10)) if inverse else (pct(v, .10), pct(v, .95))   # (score0 anchor, score10 anchor) by direction
    out[f"{key[0]}.{key[1]}"] = {"n": len(v), "current": {"lo": lo, "hi": hi}, "suggested": {"lo": round(a, 4), "hi": round(b, 4)}, "scale": scale}
print(json.dumps(out, indent=2))
