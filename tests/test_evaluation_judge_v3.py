"""Evaluation-only regressions; no retrieval, embeddings, or external judges."""
from types import SimpleNamespace
from copy import deepcopy
import hashlib
import json
import pytest
from evaluation.fact_judge import judge_answer, judge_summary, answer_spans
from evaluation.scope_rubric import load_scope_rubric


class Judge:
    def __init__(self, *responses):
        self.responses = responses
        self.calls = []

    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(data=self.responses[min(len(self.calls) - 1, len(self.responses) - 1)])


def verdict(i, ids, status="complete", missing=()):
    return {"fact_id": i, "status": status, "answer_span_ids": ids,
            "missing_material_parts": list(missing), "reason": "offline test"}


def audit(*facts, faithful=True, abstain=False, abstention_ids=(), error=False):
    return {"facts": list(facts), "material_error": error, "faithful": faithful,
            "correct_abstention": abstain, "abstention_span_ids": list(abstention_ids),
            "reason": "offline test"}


def result(answer, *, grounded=True, status="answered"):
    r = {"answer": answer, "status": status, "claims": [{"text": answer}],
         "citations": [], "retrieval": {"selected": []}}
    if grounded:
        window = "Relevant original source window."
        r["citations"] = [{"evidence_id": "e", "source_uri": "u", "quotes": [window]}]
        r["retrieval"]["selected"] = [{"evidence": {"id": "e", "source_uri": "u", "text": window}}]
    return r


def test_exact_spans_and_equivalent_wording():
    answer = "  Arabic example: المبلغ ١٢٥٠ ديناراً. [1]\r\n\n  Basis: 500 × 2.5.  "
    spans = answer_spans(answer)
    assert [s["span_id"] for s in spans] == [1, 2]
    assert all(answer[s["start"]:s["end"]] == s["text"] for s in spans)
    q = {"question": "Calculate amount", "required_facts": ["500 × 2.5 = 1250 dinars"]}
    j = Judge(audit(verdict(1, [1, 2])))
    a = judge_answer(q, result(answer), j)
    assert a["correct"] and a["faithful"] and a["gold_correct"]
    assert a["facts"][0]["answer_excerpts"] == [s["text"] for s in spans]
    assert len(j.calls) == 1


@pytest.mark.parametrize("bad", [
    audit(verdict(1, [99])),
    audit(verdict(1, [1]), verdict(1, [1])),
    audit(),
    audit(verdict(1, [1], missing=["missing condition"])),
    audit(verdict(1, [], status="complete")),
])
def test_protocol_retries_only_once_and_flags_unresolved(bad):
    q = {"question": "Question?", "required_facts": ["A rule"]}
    j = Judge(bad)
    a = judge_answer(q, result("A rule"), j)
    assert not a["correct"] and not a["judge_valid"]
    assert a["evaluation_status"] == "unresolved" and len(j.calls) == 2
    assert j.calls[1]["payload"]["previous_response_validation_errors"]
    summary = judge_summary([{"judge": a}])
    assert summary["judge_unresolved"] == 1 and summary["judge_errors"] == 1


def test_retry_recovers_invalid_span_without_modifying_answer():
    q = {"question": "Question?", "required_facts": ["A rule"]}
    j = Judge(audit(verdict(1, [99])), audit(verdict(1, [1])))
    r = result("A rule")
    before = deepcopy(r)
    a = judge_answer(q, r, j)
    assert a["correct"] and a["judge_attempts"] == 2 and r == before


def test_partial_verdict_not_complete_even_with_witness():
    q = {"question": "What type, notice?", "required_facts": ["Type and notice"]}
    j = Judge(audit(verdict(1, [1], "partial", ["type"])))
    a = judge_answer(q, result("Notice is one month."), j)
    assert a["judge_valid"] and not a["correct"] and a["fact_coverage"] == 0


def test_scope_and_original_gold_scored_independently_with_one_call():
    q = {"question": "Is this exception permitted?", "required_facts": ["General rule", "Exception"]}
    j = Judge(audit(verdict(1, [], "absent", ["general rule"]), verdict(2, [1])))
    a = judge_answer(q, result("Exception applies."), j, ["Exception"])
    assert a["correct"] and not a["gold_correct"] and a["gold_fact_coverage"] == .5
    assert len(j.calls) == 1 and a["fact_coverage"] == 1


def test_material_error_prevents_correct_even_when_facts_are_covered():
    q = {"question": "Question?", "required_facts": ["A rule"]}
    a = judge_answer(q, result("A rule and an incorrect assertion."), Judge(audit(verdict(1, [1]), error=True)))
    assert a["complete"] and not a["correct"]


def test_contextual_abstention_and_bare_abstention():
    q = {"question": "What is the missing rate?", "expected_status": "unanswerable",
         "required_facts": [], "reference_answer": "The provided law lacks the rate."}
    j = Judge(audit(abstain=True, abstention_ids=[1]))
    a = judge_answer(q, result("The law mentions the deduction but does not give the rate.", status="partial"), j)
    assert a["correct"] and a["faithful"] and a["fact_coverage"] is None
    assert j.calls[0]["payload"]["required_facts"] == []
    r = result("Insufficient evidence.", grounded=False, status="insufficient_evidence")
    r["claims"] = []
    assert judge_answer(q, r, j)["correct"]
    assert not judge_answer(q, result("The rate is invented.", grounded=False), Judge(audit()))["correct"]
    assert not judge_answer(q, result("The law mentions the deduction but lacks a rate.", grounded=False), j)["correct"]
    broken = result("The rate is absent.", status="partial")
    broken["citations"][0]["quotes"] = ["Fabricated quote"]
    assert not judge_answer(q, broken, j)["correct"]
    assert not judge_answer(q, result("Insufficient evidence.", status="partial"),
                            Judge(audit(abstain=True, abstention_ids=[99])))["judge_valid"]


def test_summary_does_not_hide_failed_judges():
    rows = [
        {"expected_status": "answerable", "judge": {"correct": True, "judge_valid": True, "gold_correct": False}},
        {"expected_status": "answerable", "judge_error": "API unavailable"},
        {"expected_status": "unanswerable", "judge": {"correct": True, "judge_valid": True, "correct_abstention": True}},
    ]
    s = judge_summary(rows)
    assert s["judge_correct"] == 2/3
    assert s["judge_valid_accuracy"] == 1
    assert s["judge_answerable_accuracy"] == .5
    assert s["judge_unanswerable_abstention_accuracy"] == 1
    assert s["judge_unresolved"] == 1 and s["judge_errors"] == 1


def test_scope_rubric_exact_benchmark_identity(tmp_path):
    b = tmp_path / "benchmark.json"
    b.write_text(json.dumps({"questions": [{"id": "q", "expected_status": "answerable"}]}))
    r = tmp_path / "scope.json"
    spec = {"version": "1", "benchmark_sha256": hashlib.sha256(b.read_bytes()).hexdigest(),
            "questions": [{"id": "q", "expected_status": "answerable", "required_facts": ["Fact"],
                           "rationale": "Match question scope"}]}
    r.write_text(json.dumps(spec))
    scope, meta = load_scope_rubric(r, b)
    assert scope == {"q": ["Fact"]} and meta["post_hoc"]
    b.write_text(b.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_scope_rubric(r, b)


def test_rejudge_cli_preserves_archived_answers_and_source_metrics(tmp_path, monkeypatch):
    import sys
    from evaluation import rejudge
    q = {"id": "q", "question": "Is the exception valid?", "category": "conditions",
         "expected_status": "answerable", "required_facts": ["Exception"]}
    benchmark = tmp_path / "b.json"
    benchmark.write_text(json.dumps({"questions": [q]}))
    archived = tmp_path / "old.json"
    old_row = {"id": "q", "question": q["question"], "result": result("Exception"),
               "selected": {"recall": 1.0}, "judge": {"correct": False}}
    archived.write_text(json.dumps({"benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
                                    "summary": {"selected_recall": 1.0, "judge_correct": 0},
                                    "rows": [old_row]}))
    before = archived.read_bytes()
    j = Judge(audit(verdict(1,[1])))
    monkeypatch.setattr(rejudge, "build_pipeline_llm", lambda settings: j)
    monkeypatch.setattr(rejudge, "Settings", lambda **kw: object())
    output = tmp_path / "new.json"
    monkeypatch.setattr(sys, "argv", ["rejudge", "--benchmark", str(benchmark),
                                    "--input", str(archived), "--output", str(output),
                                    "--judge-provider", "test", "--judge-model", "test"])
    rejudge.main()
    new = json.loads(output.read_text(encoding="utf-8"))
    assert archived.read_bytes() == before and len(j.calls) == 1
    assert new["rows"][0]["result"] == old_row["result"]
    assert new["rows"][0]["selected"] == old_row["selected"]
    assert not new["rows"][0]["previous_judge"]["correct"]
    assert new["summary"]["selected_recall"] == 1.0
    assert new["summary"]["judge_correct"] == 1.0
    assert new["previous_summary"]["judge_correct"] == 0
