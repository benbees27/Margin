"""Margin: ask questions about a folder of notes; a local model answers and cites the passages it used.

python margin.py [folder]            index .md/.txt files and open http://127.0.0.1:8702
python margin.py --model llama3.2:3b
python margin.py --selfcheck
Retrieval is BM25 over paragraphs (no embeddings needed); answers come from Ollama on this PC.
"""
import argparse
import json
import math
import os
import re
import threading
import urllib.request
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).parent
PORT = 8702
OLLAMA = "http://localhost:11434"
EXTS = {".md", ".txt", ".markdown", ".rst"}
SKIP = {"node_modules", ".git", ".venv", "venv", "__pycache__", "target", "dist", "build", ".next"}
STOP = set("""a an and are as at be but by can do does for from has have how i if in into is it its me my no not of on
or our so that the their them then there these they this to was we what when where which who why will with you your""".split())
SYSTEM = ("You answer questions using only the numbered passages from the user's notes. Cite every claim with the passage "
          "number in square brackets, like [2]. If the passages don't answer the question, say so plainly in one sentence. "
          "Be concise: a short paragraph or a few bullet points.")


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9_\-]*[a-z0-9]|[a-z0-9]", text.lower()) if w not in STOP]


def chunk(text, size=900):
    """Split into passages of about `size` chars on blank lines -> [(start_line, end_line, text)]."""
    out, buf, start, line = [], [], 1, 1
    for para in re.split(r"(\n\s*\n)", text):
        if buf and sum(map(len, buf)) + len(para) > size and para.strip():
            out.append((start, line - 1, "".join(buf).strip()))
            buf, start = [], line
        buf.append(para)
        line += para.count("\n")
    if "".join(buf).strip():
        out.append((start, line, "".join(buf).strip()))
    return out


class Index:
    def __init__(self, folder):
        self.folder, self.docs, self.files = str(Path(folder).resolve()), [], 0
        for dirpath, dirs, names in os.walk(self.folder):
            dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
            for n in names:
                p = Path(dirpath, n)
                if p.suffix.lower() not in EXTS or p.stat().st_size > 2_000_000:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                self.files += 1
                rel = p.relative_to(self.folder).as_posix()
                for a, b, t in chunk(text):
                    # the file name counts as words too, so "hackathon" finds Agent Hackathon/README.md
                    self.docs.append({"file": rel, "lines": [a, b], "text": t, "tf": Counter(tokens(rel + " " + t))})
        self.df = Counter(w for d in self.docs for w in d["tf"])
        self.avg = sum(sum(d["tf"].values()) for d in self.docs) / max(len(self.docs), 1)

    def search(self, q, k=6, k1=1.4, b=0.75):
        n, scored = len(self.docs), []
        terms = set(tokens(q))
        for d in self.docs:
            dl, s = sum(d["tf"].values()), 0.0
            for w in terms:
                f = d["tf"].get(w)
                if f:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avg))
            if s > 0:
                scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return [{"file": d["file"], "lines": d["lines"], "text": d["text"], "score": round(s, 2)} for s, d in scored[:k]]


INDEX, MODEL, LOCK = None, "qwen2.5:7b", threading.Lock()


def ollama_models():
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.load(r)["models"]]
    except (OSError, ValueError, KeyError):
        return None


def ask_stream(question, sources):
    """Yield answer text pieces from Ollama."""
    passages = "\n\n".join(f"[{i}] ({s['file']}, lines {s['lines'][0]}-{s['lines'][1]})\n{s['text']}"
                           for i, s in enumerate(sources, 1))
    body = json.dumps({"model": MODEL, "stream": True, "options": {"temperature": 0.2, "num_ctx": 8192}, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"}]}).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            msg = json.loads(line)
            if msg.get("message", {}).get("content"):
                yield msg["message"]["content"]
            if msg.get("done"):
                return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def allowed(self):
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self.send(403, {"error": "unexpected host"})  # blocks DNS-rebinding pages from reading your notes

    def do_GET(self):
        global INDEX
        if not self.allowed():
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self.send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/status":
            ix = INDEX
            return self.send(200, {"folder": ix and ix.folder, "files": ix and ix.files, "passages": ix and len(ix.docs),
                                   "model": MODEL, "models": ollama_models()})
        if u.path == "/api/index":
            if not os.path.isdir(q.get("path", "")):
                return self.send(400, {"error": "That folder doesn't exist"})
            with LOCK:
                INDEX = Index(q["path"])
            return self.send(200, {"folder": INDEX.folder, "files": INDEX.files, "passages": len(INDEX.docs)})
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/api/ask" or self.headers.get("Content-Type") != "application/json":
            return self.send(400, {"error": "Bad request"})  # JSON-only means cross-site forms can't trigger it
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}").get("q", "").strip()
        if not q or not INDEX:
            return self.send(400, {"error": "Ask a question after indexing a folder"})
        sources = INDEX.search(q)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        out = lambda o: (self.wfile.write((json.dumps(o) + "\n").encode()), self.wfile.flush())
        out({"sources": sources})
        if not sources:
            return out({"t": "Nothing in these notes mentions that. Try other words, or index a different folder."})
        try:
            for piece in ask_stream(q, sources):
                out({"t": piece})
        except OSError as e:
            out({"error": f"Couldn't reach Ollama at {OLLAMA} ({e}). Is it running?"})


def selfcheck():
    import tempfile
    assert tokens("How does the Hackathon score agents?") == ["hackathon", "score", "agents"]
    parts = chunk("# A\n\nalpha one\n\nbeta two\n\n" + "x" * 950 + "\n\ngamma", size=100)
    assert parts[0][0] == 1 and parts[-1][2] == "gamma" and all(t for _, _, t in parts), parts
    assert parts[-1][0] == 9, parts  # line numbers survive chunking
    with tempfile.TemporaryDirectory() as d:
        Path(d, "hackathon.md").write_text("Agents race on hidden tests.\n\nDeepSeek won in 81 seconds.", encoding="utf-8")
        Path(d, "garden.txt").write_text("Tomatoes need full sun and deep watering.", encoding="utf-8")
        Path(d, "node_modules").mkdir()
        Path(d, "node_modules", "x.md").write_text("hackathon hackathon hackathon", encoding="utf-8")
        ix = Index(d)
        assert ix.files == 2, ix.files
        hits = ix.search("who won the hackathon")
        assert hits[0]["file"] == "hackathon.md" and all(h["file"] != "node_modules/x.md" for h in hits), hits
        assert ix.search("tomatoes sun")[0]["file"] == "garden.txt"
        assert ix.search("quantum") == []
    print("selfcheck passed")


def main():
    global INDEX, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(ROOT.parent))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    MODEL, INDEX = a.model, Index(a.folder)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Indexed {INDEX.files} files ({len(INDEX.docs)} passages). Margin on {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
