"""Comparison runner: every question through every implemented type.

Writes results/report.md (human-readable) and results/trace.json (full
traces). Generation is optional: without LLM config the comparison still
runs with answers marked as not generated (README: "Generation is
planned to be optional").
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import yaml

from rag_playground import generate
from rag_playground.pipelines import advanced, agentic, hybrid, naive

PIPELINES = {
    "naive": naive.retrieve,
    "advanced": advanced.retrieve,
    "hybrid": hybrid.retrieve,
    "agentic": agentic.retrieve,
}
QUESTIONS_PATH = Path("questions/questions.yaml")
DEFAULT_K = 5


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    data = yaml.safe_load(path.read_text())
    return data["questions"]


def gold_metrics(question: dict, results: list[tuple]) -> tuple[bool, dict]:
    """Gold hit: every gold chunk in the final evidence; rank per hit chunk."""
    ids = [row[0] for row in results]
    ranks = {gold: ids.index(gold) + 1 for gold in question["gold"]
             if gold in ids}
    hit = len(ranks) == len(question["gold"])
    return hit, ranks


def run(out_dir: Path = Path("results")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    runs = []
    generation_on = True
    config = None
    try:
        config = generate.load_config()
    except SystemExit:
        generation_on = False
        print("note: LLM config missing — writing retrieval-only comparison",
              file=sys.stderr)
    for q in questions:
        for type_name, retrieve in PIPELINES.items():
            print(f"running {q['id']} x {type_name}", file=sys.stderr)
            result = retrieve(q["question"], k=DEFAULT_K)
            # agentic returns (evidence, trace): the trace is part of the
            # output per DESIGN §5.5 and carries gold-seen steps
            evidence, agentic_trace = result if type_name == "agentic" \
                else (result, None)
            gold_hit, gold_ranks = gold_metrics(q, evidence)
            answer = None
            if generation_on:
                # one endpoint failure must not lose the whole run
                try:
                    answer = generate.answer(q["question"], evidence, config)
                except (generate.GenerationError, httpx.HTTPError) as exc:
                    answer = {"text": f"generation failed: {exc}",
                              "model": config["model"], "usage": {}}
            runs.append({
                "question_id": q["id"],
                "question": q["question"],
                "type": type_name,
                "k": DEFAULT_K,
                "evidence": [
                    {"chunk_id": r[0], "paper": r[1], "section": r[2],
                     "score": r[3]}
                    for r in evidence
                ],
                "gold_hit": gold_hit,
                "gold_ranks": gold_ranks,
                "agentic_trace": agentic_trace,
                "answer": answer,
                "generated": answer is not None,
            })
    trace = {
        "config": {"model": config["model"] if config else None,
                   "generated": generation_on,
                   "ran_at": datetime.now(UTC).isoformat()},
        "runs": runs,
    }
    (out_dir / "trace.json").write_text(json.dumps(trace, indent=2))
    (out_dir / "report.md").write_text(render_report(trace))


def render_report(trace: dict) -> str:
    lines = ["# Comparison report", "",
             f"Generated: {trace['config']['ran_at']}",
             f"Model: {trace['config']['model'] or 'not configured'}", ""]
    lines.append("| Question | Type | Gold hit | Answer |")
    lines.append("|---|---|---|---|")
    for row in trace["runs"]:
        answer = row["answer"]["text"] if row["answer"] else "not generated"
        gold = "hit" if row["gold_hit"] else "miss"
        lines.append(f"| {row['question_id']} | {row['type']} | {gold} | "
                     f"{answer.replace('|', '\\|')} |")
    return "\n".join(lines) + "\n"
