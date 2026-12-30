"""Optional, exact-benchmark-bound question-scoped evaluation criteria."""
import hashlib
import json


def load_scope_rubric(path, benchmark):
    if path is None:
        return {}, None
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("benchmark_sha256") != hashlib.sha256(benchmark.read_bytes()).hexdigest():
        raise ValueError("Scope rubric benchmark SHA-256 mismatch.")
    bench = json.loads(benchmark.read_text(encoding="utf-8"))
    cases = bench["questions"] if isinstance(bench, dict) else bench
    entries = data["questions"]
    by_id = {q["id"]: q for q in cases}
    rows = {r["id"]: r for r in entries}
    if len(rows) != len(entries) or len(by_id) != len(cases) or set(rows) != set(by_id):
        raise ValueError("Scope rubric must contain exactly one entry per benchmark ID.")
    for qid, row in rows.items():
        expected = by_id[qid].get("expected_status", "answerable")
        facts = row["required_facts"]
        if row["expected_status"] != expected or not isinstance(facts, list):
            raise ValueError(f"Scope rubric invalid status or facts: {qid}")
        if any(not isinstance(f, str) or not f.strip() for f in facts):
            raise ValueError(f"Invalid scope criterion: {qid}")
        if len(facts) != len(set(facts)) or (expected == "unanswerable") != (not facts):
            raise ValueError(f"Duplicate or missing scope criteria: {qid}")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError(f"Scope rubric requires a review rationale: {qid}")
    return {k: r["required_facts"] for k, r in rows.items()}, {
        "version": data["version"], "sha256": hashlib.sha256(raw).hexdigest(),
        "benchmark_sha256": data["benchmark_sha256"], "post_hoc": True}
