#!/usr/bin/env python3
"""TensorF profile collector: the central server of the large-scale profiling experiment.

Standard library only. Endpoints:
  GET  /api/ping                    tiny reply, for round-trip measurement by the client
  GET  /api/speed/down?bytes=N      N random bytes (capped), for download throughput
  POST /api/speed/up                reads the body, for upload throughput
  POST /api/profiles                a tensorf.profile JSON (+ "client" block); idempotent on client.upload_id
  GET  /api/profiles?limit=N        list (token)
  GET  /api/summary                 counts + score percentiles per class (token)

Security / privacy (this is a research data collector, not a public service):
  * binds 127.0.0.1 unless --bind is given; with --bind a token is REQUIRED (TENSORF_COLLECTOR_TOKEN, header
    "Authorization: Bearer ..."). Put TLS in front (reverse proxy); Android blocks cleartext HTTP by default.
  * keys that identify a person or a network (mac_address, local_ip, ipv4/ipv6 address) are dropped server-side
    even if a client forgot to strip them. The install id is stored only as a salted hash.
  * TENSORF_COLLECTOR_UPLOAD_TOKEN (optional): a write-only token for the APK. It can be extracted from an APK, so it
    can only POST profiles; reading data needs the admin token.
  * body size is capped (2 MiB), content must be JSON with a tensorf.profile schema.
"""
import argparse, hashlib, json, os, secrets, sqlite3, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

MAX_BODY = 2 * 1024 * 1024
MAX_SPEED_BYTES = 20 * 1024 * 1024
DROP_KEYS = {"mac_address", "local_ip", "ipv4_address", "ipv6_address", "network_interfaces"}

def redact(o):
    if isinstance(o, dict):
        return {k: redact(v) for k, v in o.items() if k not in DROP_KEYS}
    if isinstance(o, list):
        return [redact(v) for v in o]
    return o

class Store:
    def __init__(self, path, salt):
        self.salt = salt.encode()
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS profiles(
            upload_id TEXT PRIMARY KEY, received REAL, install TEXT, model TEXT, soc TEXT, os TEXT,
            overall REAL, eligible INTEGER, doc TEXT)""")
        self.db.commit()
    def put(self, doc):
        cl = doc.get("client", {}) if isinstance(doc.get("client"), dict) else {}
        uid = str(cl.get("upload_id") or secrets.token_hex(8))
        inst = hashlib.sha256(self.salt + str(cl.get("install_id", "")).encode()).hexdigest()[:16]
        fp = doc.get("fingerprint", {}) if isinstance(doc.get("fingerprint"), dict) else {}
        sc = doc.get("scorecard", {}) if isinstance(doc.get("scorecard"), dict) else {}
        soc = ((doc.get("android") or {}).get("soc") or {}).get("soc_model", "") if isinstance(doc.get("android"), dict) else ""
        doc = redact(doc)
        doc.get("client", {}).pop("install_id", None)
        with self.lock:
            cur = self.db.execute("INSERT OR IGNORE INTO profiles VALUES (?,?,?,?,?,?,?,?,?)",
                (uid, time.time(), inst, str(cl.get("model", fp.get("model_name", ""))), soc, str(cl.get("os", "")),
                 sc.get("overall"), 1 if sc.get("eligible") else 0, json.dumps(doc, separators=(",", ":"))))
            self.db.commit()
            return uid, cur.rowcount == 1
    def rows(self, limit):
        with self.lock:
            return self.db.execute("SELECT upload_id,received,install,model,soc,os,overall,eligible FROM profiles ORDER BY received DESC LIMIT ?", (limit,)).fetchall()
    def docs(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute("SELECT doc FROM profiles")]

def pct(vals, p):
    v = sorted(vals)
    if not v: return None
    k = (len(v) - 1) * p
    f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def summarize(docs):
    per = {}
    for d in docs:
        for c in (d.get("scorecard") or {}).get("classes", []):
            if "score" in c: per.setdefault(c["name"], []).append(c["score"])
    out = {"profiles": len(docs), "classes": {}}
    for k, v in per.items():
        out["classes"][k] = {"n": len(v), "p10": pct(v, .1), "p50": pct(v, .5), "p90": pct(v, .9)}
    return out

def make_server(host, port, store, token, upload_token=""):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def _send(self, code, body=b"{}", ctype="application/json"):
            if isinstance(body, (dict, list)): body = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            if self.command != "HEAD": self.wfile.write(body)
        def _auth(self, upload=False):
            # admin token: everything. upload token (shipped inside the APK, so assume it leaks): POST /api/profiles only.
            if not token: return True
            h = self.headers.get("Authorization", "")
            if secrets.compare_digest(h, "Bearer " + token): return True
            return bool(upload and upload_token and secrets.compare_digest(h, "Bearer " + upload_token))
        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/api/ping": return self._send(200, b"{}")
            if u.path == "/api/speed/down":
                n = max(0, min(int(q.get("bytes", ["1000000"])[0]), MAX_SPEED_BYTES))
                self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(n)); self.end_headers()
                chunk = os.urandom(65536); left = n
                while left > 0:
                    w = chunk[:min(left, len(chunk))]; self.wfile.write(w); left -= len(w)
                return
            if not self._auth(): return self._send(401, {"error": "unauthorized"})
            if u.path == "/api/profiles":
                rows = store.rows(min(int(q.get("limit", ["50"])[0]), 500))
                return self._send(200, [dict(zip(("upload_id", "received", "install", "model", "soc", "os", "overall", "eligible"), r)) for r in rows])
            if u.path == "/api/summary": return self._send(200, summarize(store.docs()))
            self._send(404, {"error": "not found"})
        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length", "0"))
            if u.path == "/api/speed/up":
                t0 = time.time(); got = 0
                while got < n:
                    b = self.rfile.read(min(65536, n - got))
                    if not b: break
                    got += len(b)
                return self._send(200, {"bytes": got, "server_ms": (time.time() - t0) * 1000})
            if not self._auth(upload=(u.path == "/api/profiles")):
                self.rfile.read(min(n, MAX_BODY)); return self._send(401, {"error": "unauthorized"})
            if u.path != "/api/profiles": return self._send(404, {"error": "not found"})
            if n <= 0 or n > MAX_BODY:
                if n > 0: self.rfile.read(min(n, MAX_BODY))
                return self._send(413 if n > MAX_BODY else 400, {"error": "bad size"})
            try:
                doc = json.loads(self.rfile.read(n))
                assert isinstance(doc, dict) and str(doc.get("schema", "")).startswith("tensorf.profile/")
            except Exception:
                return self._send(400, {"error": "not a tensorf.profile document"})
            uid, created = store.put(doc)
            self._send(201 if created else 200, {"id": uid, "duplicate": not created})
    return ThreadingHTTPServer((host, port), H)

def load_settings(files=None):
    """[collector] section of the shared tensorf.toml, then TENSORF_COLLECTOR_* env. (CLI flags are applied by main()).
    Same precedence and same file as the C++ side; unknown keys and secrets in the file are errors."""
    import tomllib
    cfg = {"bind": "127.0.0.1", "port": 8088, "db": "profiles.sqlite", "url": "http://127.0.0.1:8088"}
    xdg = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    paths = [os.path.join(xdg, "tensorf", "tensorf.toml"), "tensorf.toml"]
    if os.environ.get("TENSORF_CONFIG"): paths.append(os.environ["TENSORF_CONFIG"])
    paths += list(files or [])
    for p in paths:
        if not os.path.exists(p):
            if p in (files or []): sys.exit(f"cannot open config file {p}")
            continue
        with open(p, "rb") as f: sec = tomllib.load(f).get("collector", {})
        for k, v in sec.items():
            if any(w in k.lower() for w in ("token", "salt", "secret", "password")):
                sys.exit(f"{p}: collector.{k} looks like a secret; use the environment (TENSORF_COLLECTOR_{k.upper()})")
            if k not in cfg: sys.exit(f"{p}: unknown key collector.{k} (known: {', '.join(cfg)})")
            cfg[k] = v
    for k, typ in (("bind", str), ("port", int), ("db", str), ("url", str)):
        e = os.environ.get("TENSORF_COLLECTOR_" + k.upper())
        if e is not None: cfg[k] = typ(e)
    return cfg

def main():
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument("--config", action="append", default=[])
    known, _ = pre.parse_known_args()
    cfg = load_settings(known.config)
    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--bind", default=cfg["bind"]); ap.add_argument("--port", type=int, default=cfg["port"])
    ap.add_argument("--db", default=cfg["db"])
    a = ap.parse_args()
    token = os.environ.get("TENSORF_COLLECTOR_TOKEN", "")
    if a.bind not in ("127.0.0.1", "localhost", "::1") and not token:
        sys.exit("refusing to listen on a non-loopback address without TENSORF_COLLECTOR_TOKEN")
    salt = os.environ.get("TENSORF_COLLECTOR_SALT") or secrets.token_hex(16)
    if not os.environ.get("TENSORF_COLLECTOR_SALT"): print("note: random install-id salt; set TENSORF_COLLECTOR_SALT to keep hashes stable across restarts")
    srv = make_server(a.bind, a.port, Store(a.db, salt), token, os.environ.get("TENSORF_COLLECTOR_UPLOAD_TOKEN", ""))
    print(f"collector on {a.bind}:{a.port}, db {a.db}, auth {'on' if token else 'off (loopback only)'}")
    srv.serve_forever()

if __name__ == "__main__":
    main()
