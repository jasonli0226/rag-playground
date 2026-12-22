"""Agentic RAG: an LLM controller loop that decides, searches, assesses,
and reformulates (DESIGN §5.5).

The controller is the LLM: it writes each query and judges whether the
evidence is enough. There is no rule-based fallback; if the LLM is
unreachable, the run fails with a clear error rather than substituting a
scripted loop.
"""

import json
import sys

import httpx

MAX_SEARCHES = 4

CONTROLLER_SCHEMA = (
    'Reply with exactly one JSON object, no prose:\n'
    '{"action": "search", "query": "...", "reason": "..."} to search, or\n'
    '{"action": "answer", "enough": true, "note": "..."} to answer from '
    'the evidence collected so far.')


class ControllerError(RuntimeError):
    """The controller LLM is unreachable or answered unusably."""


def _controller_prompt(question: str, steps: list[dict],
                       seen: list[dict]) -> str:
    lines = [
        f"Question: {question}",
        "",
        "You drive retrieval for this question. Search rounds so far:",
    ]
    if not steps:
        lines.append("(none yet)")
    for i, step in enumerate(steps, 1):
        lines.append(f"{i}. query: {step['query']!r} ({step['reason']})")
        for c in step["retrieved"]:
            lines.append(
                f"   [{c['chunk_id']}] {c['paper']} ({c['section']}): "
                f"{c['text'][:160]}")
    lines.append("")
    lines.append(
        "When writing a new query, prefer the CORPUS's own wording over "
        "the question's paraphrase: pick phrases the target paper would "
        "literally contain (section headings, technical terms), not the "
        "question's phrasing.")
    lines.append("")
    lines.append(CONTROLLER_SCHEMA)
    return "\n".join(lines)


def _parse(raw: str) -> dict:
    # tolerate markdown fences and leading prose around the JSON object
    text = raw.strip()
    if "```" in text:
        for part in text.split("```"):
            part = part.strip()
            if part.startswith("{"):
                text = part
                break
    start = text.find("{")
    if start == -1:
        raise ControllerError(f"controller returned no JSON object: {raw[:120]}")
    try:
        obj = json.loads(text[start:text.rfind("}") + 1])
    except json.JSONDecodeError as exc:
        raise ControllerError(
            f"controller returned unparseable JSON: {raw[:120]}") from exc
    action = obj.get("action")
    if action not in ("search", "answer"):
        raise ControllerError(f"unknown controller action: {action!r}")
    if action == "search" and not obj.get("query"):
        raise ControllerError("search action without a query")
    return obj


def _call_llm(prompt: str, config: dict) -> str:
    try:
        response = httpx.post(
            f"{config['base_url'].rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {config['api_key']}"},
            json={
                "model": config["model"],
                "temperature": config["temperature"],
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120.0,
        )
    except httpx.HTTPError as exc:
        raise ControllerError(f"controller LLM unreachable: {exc}") from exc
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ControllerError(
            f"controller LLM request failed: {exc}") from exc
    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise ControllerError(
            f"unexpected controller response shape: {response.text[:200]}"
        ) from exc
    if not text:
        raise ControllerError("controller LLM returned an empty completion")
    return text


def run_loop(question: str, k: int, *, hybrid_fn, llm_fn,
             max_searches: int = MAX_SEARCHES,
             first_search_is_question: bool = True) -> tuple[list, dict]:
    """Run the controller loop; return (final evidence, full trace).

    The first search uses the question verbatim — the reformulation
    space a controller works in starts from the question, and a
    controller-written paraphrase of the question can be a worse query
    than the question itself.
    """
    steps: list[dict] = []
    chunks_seen: list[dict] = []
    best: dict[str, tuple] = {}  # chunk_id -> row, first rank wins
    searches = 0
    while True:
        raw = llm_fn(_controller_prompt(question, steps, chunks_seen))
        decision = _parse(raw)
        if decision["action"] == "answer":
            break
        if searches >= max_searches:
            # step limit reached: answer from what was collected
            break
        searches += 1
        query = question if (searches == 1 and first_search_is_question) \
            else decision["query"]
        rows = list(hybrid_fn(query, k))
        step = {
            "query": query,
            "reason": decision.get("reason", ""),
            "retrieved": [{"chunk_id": r[0], "paper": r[1], "section": r[2],
                           "text": r[4]} for r in rows],
        }
        steps.append(step)
        for rank, row in enumerate(rows, 1):
            cid = row[0]
            if cid not in best:
                best[cid] = row
                chunks_seen.append(
                    {"chunk_id": cid, "step": searches, "rank": rank})
    trace = {"steps": steps, "chunks_seen": chunks_seen,
             "searches": searches}
    # final selection: first rank across all steps, at most k
    evidence = sorted(best.values(),
                      key=lambda r: next(c["rank"] for c in chunks_seen
                                         if c["chunk_id"] == r[0]))
    return evidence[:k], trace


def retrieve(question: str, k: int, **kwargs) -> list:
    from ragdemo.generate import load_config
    from ragdemo.pipelines.hybrid import retrieve as hybrid_retrieve

    def hybrid_fn(q, n):
        return hybrid_retrieve(q, n)

    evidence, _trace = run_loop(
        question, k, hybrid_fn=hybrid_fn,
        llm_fn=lambda prompt, config=None: _call_llm(
            prompt, config or load_config()))
    return evidence


if __name__ == "__main__":
    rows = retrieve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    for chunk_id, paper, section, score, text in rows:
        print(f"{chunk_id}\t{paper}\t{section}\t{score:.4f}\t"
              f"{text[:100].replace(chr(10), ' ')}")
