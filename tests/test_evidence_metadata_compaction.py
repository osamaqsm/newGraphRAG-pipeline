"""Regression tests for metadata compaction at the LLM payload boundary."""
import json
from types import SimpleNamespace

from app.knowledge_graph.models import Candidate, EvidenceUnit
from app.retrieval import evidence_ranking as ranking


def candidate(i, metadata):
    ev = EvidenceUnit(
        id=str(i), source_uri=f"urn:test:source:{i}", text="Exact original text.",
        source_text_index=0, start=0, end=len("Exact original text."),
        locator=f"Document > Source {i}", context=f"Source {i}",
        identifiers=(str(i),), source_metadata=tuple(metadata),
    )
    return Candidate(evidence=ev, issue_ids={"I1"}, score=1.0 / i,
                     priority=True, legal_roles={"qualifier"})


def test_compaction_preserves_every_distinct_source_qualified_pair():
    pairs = (
        ("Document / page", "8"), ("Document / page", "2"),
        ("Document / page", "8"), ("Table / page", "8"),
        ("Table / row", "3"), ("Table / column", "النسبة"),
        ("Table / cell", "12%"), ("Table / cell", "0%"),
        ("Table / column", "القيمة"), ("Source / version", "2025"),
    )
    grouped = ranking.compact_source_metadata(pairs)
    assert grouped == {
        "Document / page": ["8", "2"], "Table / page": ["8"],
        "Table / row": ["3"], "Table / column": ["النسبة", "القيمة"],
        "Table / cell": ["12%", "0%"], "Source / version": ["2025"],
    }
    assert {(key, value) for key, values in grouped.items() for value in values} == set(pairs)
    assert ranking.compact_source_metadata(()) == {}


def test_payload_keeps_original_source_and_metadata_unmodified():
    metadata = (("Parent / page", "1"), ("Parent / page", "2"))
    c = candidate(1, metadata)
    payload = ranking.evidence_payload(c, "E1")
    assert payload == {
        "evidence_id": "E1", "text": c.evidence.text, "source_uri": c.evidence.source_uri,
        "locator": c.evidence.locator, "issues": ["I1"], "legal_dependency": True,
        "legal_roles": ["qualifier"], "source_metadata": {"Parent / page": ["1", "2"]},
    }
    assert c.evidence.source_metadata == metadata
    payload["source_metadata"]["Parent / page"].append("3")
    assert c.evidence.source_metadata == metadata
    assert c.score == 1.0


def test_compaction_fits_more_ranked_evidence_under_same_budget(monkeypatch):
    # Deterministic byte accounting, independent of external tokenizer data.
    monkeypatch.setattr(ranking, "token_count", lambda s: len(s.encode("utf-8")))
    key = "Long inherited source identification / " * 5 + "pages"
    metadata = tuple((key, str(i)) for i in range(1, 56))
    candidates = [candidate(i, metadata) for i in range(1, 4)]

    def cost(payload):
        return len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 8

    compact = [ranking.evidence_payload(c, f"E{i}") for i, c in enumerate(candidates, 1)]
    originals = [dict(p, source_metadata=c.evidence.source_metadata)
                 for p, c in zip(compact, candidates)]
    budget = cost(originals[0]) + cost(originals[1]) - 1
    assert sum(map(cost, compact)) <= budget
    settings = SimpleNamespace(evidence_candidates=3, evidence_context_budget=budget)
    selected, used = ranking.shortlist(candidates, settings)
    assert [c.evidence.id for _, c, _ in selected] == ["1", "2", "3"]
    assert [p for _, _, p in selected] == compact
    assert used == sum(map(cost, compact)) <= budget
    assert all(c.evidence.source_metadata == metadata for c in candidates)
    assert [c.score for c in candidates] == [1.0, 0.5, 1.0 / 3]
