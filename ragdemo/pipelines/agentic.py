"""Agentic RAG: an LLM controller loop that decides, searches, assesses,
and reformulates (DESIGN §5.5).

The controller is the LLM: it writes each query and judges whether the
evidence is enough. There is no rule-based fallback; if the LLM is
unreachable, the run fails with a clear error rather than substituting a
scripted loop.
"""

import json
import sys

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
    from ragdemo.generate import GenerationError, chat

    try:
        text, _usage = chat([{"role": "user", "content": prompt}], config)
    except GenerationError as exc:
        raise ControllerError(f"controller LLM failed: {exc}") from exc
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
            stopped_by = "controller"
            break
        if searches >= max_searches:
            # step limit reached: answer from what was collected
            stopped_by = "step_limit"
            break
        if searches >= max_searches:
            # step limit reached: answer from what was collected
            stopped_by = "step_limit"
            break
        searches += 1
        use_question = searches == 1 and first_search_is_question
        query = question if use_question else decision["query"]
        rows = list(hybrid_fn(query, k))
        step = {
            "query": query,
            "query_source": "question" if use_question else "controller",
            "reason": ("first search uses the question verbatim"
                       if use_question else decision.get("reason", "")),
            "retrieved": [{"chunk_id": r[0], "paper": r[1], "section": r[2],
                           "text": r[4]} for r in rows],
        }
        steps.append(step)
        for rank, row in enumerate(rows, 1):
            cid = row[0]
            if cid not in best:
                # (row, first step, first rank): first rank wins
                best[cid] = (row, searches, rank)
                chunks_seen.append(
                    {"chunk_id": cid, "step": searches, "rank": rank})
        if searches >= max_searches:
            # the step limit is checked after a search runs, so the loop
            # always performs up to max_searches searches, no more
            stopped_by = "step_limit"
            break
    trace = {"steps": steps, "chunks_seen": chunks_seen,
             "searches": searches, "stopped_by": stopped_by}
    # final selection: the controller picks at most k of the collected
    # chunks (DESIGN §5.5 step 6); the collected order only orders the
    # prompt, it does not decide the outcome
    collected = sorted(best.values(), key=lambda item: (item[1], item[2]))
    evidence = _select(collected, k, llm_fn, question)
    return evidence, trace


_SELECTION_SCHEMA = (
    'Reply with exactly one JSON object, no prose:\n'
    '{"action": "answer", "selected": ["chunk_id", ...]}\n'
    'at most %d chunk IDs, from the list above, best first.')


def _select(collected: list, k: int, llm_fn, question: str) -> list:
    """Controller picks at most k chunk IDs from the collected chunks."""
    # no chunks collected: no selection call needed
    if not collected:
        return []
    lines = [f"Question: {question}", "",
             "You collected these chunks while searching:"]
    for row, step, rank in collected:
        lines.append(f"[{row[0]}] {row[1]} ({row[2]}) "
                     f"found in search {step}, rank {rank}: {row[4][:160]}")
    lines.append("")
    lines.append(_SELECTION_SCHEMA % k)
    raw = llm_fn("\n".join(lines))
    obj = _parse(raw)
    selected = obj.get("selected")
    if obj["action"] != "answer" or not isinstance(selected, list):
        raise ControllerError(f"unexpected selection response: {raw[:120]}")
    by_id = {item[0][0]: item[0] for item in collected}
    # filter unknown IDs first, then cap at k: unknown picks must not
    # consume slots that real chunks could fill
    picked = [by_id[cid] for cid in selected if cid in by_id][:k]
    return picked


def retrieve(question: str, k: int, **kwargs) -> tuple[list, dict]:
    """Return (final evidence, full trace); the trace is part of the
    output per DESIGN §5.5 and feeds the compare metrics."""
    from ragdemo.generate import load_config
    from ragdemo.pipelines.hybrid import retrieve as hybrid_retrieve

    def hybrid_fn(q, n):
        return hybrid_retrieve(q, n)

    return run_loop(
        question, k, hybrid_fn=hybrid_fn,
        llm_fn=lambda prompt, config=None: _call_llm(
            prompt, config or load_config()))


if __name__ == "__main__":
    rows = retrieve(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    for chunk_id, paper, section, score, text in rows:
        print(f"{chunk_id}\t{paper}\t{section}\t{score:.4f}\t"
              f"{text[:100].replace(chr(10), ' ')}")
