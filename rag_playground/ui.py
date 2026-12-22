"""Local question UI (DESIGN §7.1): a small web page to try one question
through all five types side by side.

Stdlib http.server only — no web framework. Each question is independent
(no chat history). Gold hit/rank is shown only for a provided question;
a typed question has no gold label.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag_playground import generate, graphrag
from rag_playground.compare import gold_metrics, load_questions
from rag_playground.pipelines import advanced, agentic, hybrid, naive

PIPELINES = {
    "naive": naive.retrieve,
    "advanced": advanced.retrieve,
    "hybrid": hybrid.retrieve,
    "graphrag": graphrag.retrieve_question,
    "agentic": agentic.retrieve,
}
CANDIDATES_DEFAULT = {"naive": None, "advanced": 25, "hybrid": 50,
                      "graphrag": None, "agentic": None}
DEFAULT_K = 5
QUESTIONS_PATH = Path("questions/questions.yaml")


def _provided_questions() -> list[dict]:
    """Provided questions are monkeypatched in tests via load_questions."""
    return load_questions(QUESTIONS_PATH)


def _steps_for(type_name: str, result, evidence) -> int:
    if type_name == "agentic":
        return result[1]["searches"]
    if type_name == "graphrag":
        return 2  # anchor search + graph expansion
    return 1


def run_question(question: str, k: int = DEFAULT_K) -> dict:
    """Run one question through all five types; return the page payload."""
    provided = None
    for q in _provided_questions():
        if q["question"] == question:
            provided = q
            break
    results = {}
    for type_name, retrieve in PIPELINES.items():
        kwargs = {}
        default = CANDIDATES_DEFAULT[type_name]
        if default is not None:
            kwargs["candidates"] = default
        start = time.perf_counter()
        try:
            result = retrieve(question, k=k, **kwargs)
        except Exception as exc:  # noqa: BLE001 — one type failing must not kill the page
            results[type_name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        retrieval_seconds = time.perf_counter() - start
        evidence, trace = result if type_name == "agentic" \
            else (result, None)
        row = {
            "evidence": [
                {"chunk_id": r[0], "paper": r[1], "section": r[2],
                 "score": r[3], "text": r[4]}
                for r in evidence
            ],
            "steps": _steps_for(type_name, result, evidence),
            "retrieval_seconds": round(retrieval_seconds, 3),
        }
        if provided is not None:
            row["gold_hit"], row["gold_ranks"] = gold_metrics(
                provided, evidence)
        if type_name == "agentic":
            row["agentic_trace"] = {
                "steps": [
                    {"query": s["query"], "query_source": s["query_source"],
                     "reason": s["reason"]}
                    for s in trace["steps"]
                ],
                "stopped_by": trace["stopped_by"],
            }
        config = generate.load_config()
        try:
            row["answer"] = generate.answer(question, evidence, config)
        except Exception as exc:  # noqa: BLE001 — generation failure shows inline
            row["answer"] = {"text": f"generation failed: {exc}",
                             "model": config["model"], "usage": {}}
        results[type_name] = row
    gold_payload = None
    if provided is not None:
        gold_payload = {"id": provided["id"],
                        "chunks": provided["gold"]}
    return {"question": question, "gold": gold_payload, "results": results}


def make_server(addr: tuple[str, int]) -> ThreadingHTTPServer:
    questions = _provided_questions()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, INDEX_HTML.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/questions":
                body = json.dumps(
                    [{"id": q["id"], "question": q["question"]}
                     for q in questions]).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/ask":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length))
                question = payload["question"]
            except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
                self._send(400, b"malformed request", "text/plain")
                return
            if not question.strip():
                self._send(400, b"empty question", "text/plain")
                return
            body = json.dumps(run_question(question)).encode()
            self._send(200, body, "application/json")

        def log_message(self, *args) -> None:  # keep the demo console quiet
            pass

    return ThreadingHTTPServer(addr, Handler)


INDEX_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>rag_playground</title>
<style>
 body { font-family: sans-serif; margin: 2rem auto; max-width: 72rem; }
 .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr)); gap: 1rem; }
 .card { border: 1px solid #ccc; border-radius: 6px; padding: 0.75rem; }
 .card h3 { margin-top: 0; }
 .hit { color: #0a7d24; font-weight: bold; }
 .miss { color: #b3261e; font-weight: bold; }
 .chunk { font-size: 0.85rem; margin: 0.4rem 0; border-left: 3px solid #ddd; padding-left: 0.5rem; }
 .meta { color: #666; font-size: 0.8rem; }
</style></head>
<body>
<h1>RAG types demo</h1>
<p>Pick a provided question or type your own. Each question is independent.</p>
<div id="qlist"></div>
<form id="f">
 <input id="q" size="80" placeholder="Your question about the corpus">
 <button>Ask all five</button>
</form>
<div id="out"></div>
<script>
fetch('/api/questions').then(r => r.json()).then(qs => {
  const d = document.getElementById('qlist');
  for (const q of qs) {
    const b = document.createElement('button');
    b.textContent = q.id + ': ' + q.question;
    b.onclick = () => { document.getElementById('q').value = q.question; ask(); };
    d.appendChild(b);
    d.appendChild(document.createTextNode(' '));
  }
});
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
async function ask() {
  const q = document.getElementById('q').value;
  const out = document.getElementById('out');
  out.innerHTML = '<p>Running all five types…</p>';
  const r = await fetch('/api/ask', {method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q})});
  if (!r.ok) { out.innerHTML = '<p>Error ' + r.status + '</p>'; return; }
  const data = await r.json();
  let html = '<h2>' + esc(data.question) + '</h2>';
  if (data.gold) html += '<p class="meta">Provided question ' + esc(data.gold.id) +
    ' — gold chunks: ' + data.gold.chunks.map(esc).join(', ') + '</p>';
  html += '<div class="cards">';
  for (const [type, row] of Object.entries(data.results)) {
    html += '<div class="card"><h3>' + esc(type) + '</h3>';
    if (row.error) { html += '<p class="miss">error: ' + esc(row.error) + '</p></div>'; continue; }
    html += '<p class="meta">' + row.steps + ' step(s), ' + row.retrieval_seconds + 's';
    if (row.gold_hit !== undefined)
      html += ' — <span class="' + (row.gold_hit ? 'hit">gold hit' : 'miss">gold miss') + '</span>'
        + ' ' + JSON.stringify(row.gold_ranks);
    html += '</p>';
    for (const ev of row.evidence)
      html += '<div class="chunk"><b>' + esc(ev.chunk_id) + '</b> <span class="meta">'
        + esc(ev.paper) + ' / ' + esc(ev.section) + '</span><br>' + esc(ev.text.slice(0, 240)) + '…</div>';
    if (row.agentic_trace) {
      html += '<p class="meta">controller:</p>';
      for (const s of row.agentic_trace.steps)
        html += '<div class="meta">' + s.query_source + ': ' + esc(s.query) + ' — ' + esc(s.reason) + '</div>';
    }
    html += '<p><b>Answer:</b> ' + esc(row.answer.text) + '</p></div>';
  }
  html += '</div>';
  out.innerHTML = html;
}
document.getElementById('f').onsubmit = e => { e.preventDefault(); ask(); };
</script>
</body></html>
"""


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = make_server((host, port))
    print(f"serving on http://{host}:{port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
