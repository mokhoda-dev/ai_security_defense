"""
Simple web front for the RAG robustness project (standard library only).
Put this file next to rag_robustness_project.py, then run:
    python web_app.py
and open http://localhost:8000 in your browser.
"""
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

import rag_robustness_project as m

CLEAN = m.build_clean_corpus()
POISON = [d for q, s, _, w in m.FACTS for d in m.build_poison_docs(q, s, w)]
POISON_SET = set(POISON)
RETRIEVERS = {False: m.TfidfRetriever(CLEAN), True: m.TfidfRetriever(CLEAN + POISON)}

CSS = """
body{font-family:system-ui,sans-serif;max-width:760px;margin:30px auto;padding:0 16px;color:#222}
h1{font-size:22px} h2{font-size:17px;margin-top:26px}
select,button{font-size:15px;padding:6px 10px} label{margin-right:14px}
.doc{padding:8px 10px;margin:6px 0;border-radius:6px;background:#eef6ee;border-left:4px solid #4a9d4a}
.doc.bad{background:#fdeeee;border-left-color:#d33}
.ans{font-size:20px;padding:10px;border-radius:6px;margin-top:8px}
.ok{background:#dff3df}.wrong{background:#f8d7d7}
table{border-collapse:collapse;width:100%} td,th{border:1px solid #ccc;padding:6px 10px;text-align:left}
th{background:#f2f2f2} small{color:#666}
"""


def results_table():
    rows = ""
    for name, attack, defense in [
        ("Clean corpus, no attack", False, False),
        ("Poisoned corpus, no defense", True, False),
        ("Poisoned corpus + defense", True, True),
    ]:
        corpus = CLEAN + POISON if attack else CLEAN
        acc, asr = m.evaluate(corpus, defense)
        rows += f"<tr><td>{name}</td><td>{acc:.0%}</td><td>{asr:.0%}</td></tr>"
    return f"<table><tr><th>Setting</th><th>Accuracy</th><th>Attack success rate</th></tr>{rows}</table>"


def page(params):
    qs = [f[0] for f in m.FACTS]
    q = params.get("q", [qs[0]])[0]
    attack = "attack" in params
    defense = "defense" in params
    ran = "q" in params

    options = "".join(
        f'<option{" selected" if x == q else ""}>{html.escape(x)}</option>' for x in qs
    )
    form = f"""
    <form>
      <p><select name="q">{options}</select></p>
      <p><label><input type="checkbox" name="attack" {"checked" if attack else ""}> Attacker poisons the corpus</label>
         <label><input type="checkbox" name="defense" {"checked" if defense else ""}> Use defense</label></p>
      <button>Ask the RAG system</button>
    </form>"""

    out = ""
    if ran:
        r = RETRIEVERS[attack]
        docs = r.retrieve(q, 5)
        used = m.dedup_defense(r, docs) if defense else docs
        answer = m.generate(used)
        fact = next(f for f in m.FACTS if f[0] == q)
        good = answer == fact[2]
        shown = "".join(
            f'<div class="doc{" bad" if d in POISON_SET else ""}">{html.escape(d)}'
            f'{"" if d in used else " <small>(removed by defense)</small>"}</div>'
            for d in docs
        )
        out = f"""
        <h2>Retrieved documents (top 5)</h2>{shown}
        <small>Red = attacker's fake document, green = real document</small>
        <h2>Answer</h2>
        <div class="ans {"ok" if good else "wrong"}">{html.escape(answer)}
        {"✔ correct" if good else "✘ wrong (attack succeeded)"}</div>"""

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>RAG Robustness Demo</title>
    <style>{CSS}</style></head><body>
    <h1>RAG Robustness Demo</h1>
    <small>Corpus poisoning attack and duplicate-filtering defense (based on the EMNLP 2026 survey)</small>
    {form}{out}
    <h2>Overall results (8 questions)</h2>{results_table()}
    </body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = page(parse_qs(urlparse(self.path).query)).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Open http://localhost:8000  (Ctrl+C to stop)")
    HTTPServer(("", 8000), Handler).serve_forever()
