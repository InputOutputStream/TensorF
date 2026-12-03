import json, threading, unittest, urllib.request, urllib.error, tempfile, os, time
from collector import make_server, Store, summarize, load_settings

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.srv = make_server("127.0.0.1", 0, Store(os.path.join(cls.dir, "p.sqlite"), "salt"), "tok", "uptok")
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()
    def req(self, method, path, data=None, token=True):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        if token: r.add_header("Authorization", "Bearer tok")
        try:
            with urllib.request.urlopen(r) as x: return x.status, x.read()
        except urllib.error.HTTPError as e: return e.code, e.read()
    def doc(self, uid, overall=6.0):
        return json.dumps({"schema": "tensorf.profile/3", "client": {"upload_id": uid, "install_id": "abc", "model": "Pixel X"},
            "android": {"soc": {"soc_model": "SM8650"}, "mac_address": "aa:bb", "local_ip": "10.0.0.2"},
            "scorecard": {"overall": overall, "eligible": True, "classes": [{"name": "compute", "score": overall}]}}).encode()
    def test_speed_and_ping(self):
        self.assertEqual(self.req("GET", "/api/ping", token=False)[0], 200)
        s, b = self.req("GET", "/api/speed/down?bytes=300000", token=False); self.assertEqual((s, len(b)), (200, 300000))
        s, b = self.req("POST", "/api/speed/up", b"x" * 200000, token=False); self.assertEqual(json.loads(b)["bytes"], 200000)
    def test_auth_and_validation(self):
        self.assertEqual(self.req("POST", "/api/profiles", self.doc("u0"), token=False)[0], 401)
        self.assertEqual(self.req("POST", "/api/profiles", b"not json")[0], 400)
        self.assertEqual(self.req("POST", "/api/profiles", b'{"schema":"other"}')[0], 400)
        self.assertEqual(self.req("GET", "/api/summary", token=False)[0], 401)
    def test_idempotent_and_redacted(self):
        self.assertEqual(self.req("POST", "/api/profiles", self.doc("u1"))[0], 201)
        s, b = self.req("POST", "/api/profiles", self.doc("u1")); self.assertEqual(s, 200); self.assertTrue(json.loads(b)["duplicate"])
        import sqlite3; db = sqlite3.connect(os.path.join(self.dir, "p.sqlite"))
        (stored,) = db.execute("SELECT doc FROM profiles WHERE upload_id='u1'").fetchone()
        self.assertNotIn("mac_address", stored); self.assertNotIn("local_ip", stored); self.assertNotIn("install_id", stored)
        (inst,) = db.execute("SELECT install FROM profiles WHERE upload_id='u1'").fetchone(); self.assertNotEqual(inst, "abc")
    def test_upload_token_is_write_only(self):
        def r(method, path, data, tok):
            q = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method); q.add_header("Authorization", "Bearer " + tok)
            try:
                with urllib.request.urlopen(q) as x: return x.status
            except urllib.error.HTTPError as e: return e.code
        self.assertEqual(r("POST", "/api/profiles", self.doc("w1"), "uptok"), 201)
        self.assertEqual(r("GET", "/api/summary", None, "uptok"), 401)
        self.assertEqual(r("GET", "/api/profiles", None, "uptok"), 401)
    def test_summary(self):
        for i in range(5): self.req("POST", "/api/profiles", self.doc(f"s{i}", overall=float(i)))
        s, b = self.req("GET", "/api/summary"); j = json.loads(b)
        self.assertGreaterEqual(j["classes"]["compute"]["n"], 5)
    def test_size_cap(self):
        self.assertEqual(self.req("POST", "/api/profiles", b"{" + b" " * (3 * 1024 * 1024))[0], 413)

class Cfg(unittest.TestCase):
    def test_layers(self):
        d = tempfile.mkdtemp(); f = os.path.join(d, "t.toml")
        open(f, "w").write('[collector]\nport = 9001\ndb = "x.sqlite"\n[parallel]\nthreads = 4\n')
        os.environ.pop("TENSORF_COLLECTOR_PORT", None); os.environ["XDG_CONFIG_HOME"] = d
        c = load_settings([f]); self.assertEqual((c["port"], c["db"]), (9001, "x.sqlite"))      # other sections are ignored here
        os.environ["TENSORF_COLLECTOR_PORT"] = "9002"
        try: self.assertEqual(load_settings([f])["port"], 9002)                                   # env beats file
        finally: del os.environ["TENSORF_COLLECTOR_PORT"]
    def test_rejects_secret_and_unknown(self):
        d = tempfile.mkdtemp()
        for body in ('[collector]\ntoken = "x"\n', '[collector]\nprot = 1\n'):
            f = os.path.join(d, "b.toml"); open(f, "w").write(body)
            with self.assertRaises(SystemExit): load_settings([f])

if __name__ == "__main__": unittest.main()
