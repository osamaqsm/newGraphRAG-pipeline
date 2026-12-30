from types import SimpleNamespace
from pathlib import Path
import json
import hashlib
import pytest
from evaluation.judge_v4 import evaluate, summary, load_rubric, value_present
from evaluation.calibrate_judge_v4 import fixture_result, calibration_summary
from evaluation.rejudge_v4 import compare_review,digest_json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/evaluation_rubrics"


class Judge:
    def __init__(self,*responses):
        self.responses=responses
        self.calls=[]
    def generate_structured(self,**kwargs):
        self.calls.append(kwargs)
        response=self.responses[min(len(self.calls)-1,len(self.responses)-1)]
        if isinstance(response,Exception):
            raise response
        return SimpleNamespace(data=response)


def atom(i,criterion,values=None):
    return {"id":i,"criterion":criterion,"values":values or []}


def verdict(i,state,spans):
    return {"id":i,"state":state,"spans":spans,"reason":"offline fixture"}


def review(*atoms,error=False,faithful=True,abstain=False,claims=True,ab_ids=()):
    return {"atoms":list(atoms),"material_error":error,"faithful":faithful,
            "abstention":abstain,"substantive_claims":claims,
            "abstention_spans":list(ab_ids),"reason":"offline fixture"}


def sample(answer,window="The limit is ten days."):
    return fixture_result({"answer":answer,"cited_windows":[window] if window else []})


def test_two_blind_passes_and_exact_spans():
    q={"question":"ما الحد؟"}
    atoms=[atom("A","عشرة أيام",[["10","عشرة"]])]
    r=review(verdict("A","present",[1]))
    j=Judge(r)
    ev=evaluate(q,sample("الحد عشرة أيام. [1]"),atoms,j)
    assert ev["answer_accuracy"] and ev["completeness"]==1 and ev["faithfulness"]
    assert len(j.calls)==2
    assert j.calls[0]["payload"]==j.calls[1]["payload"]
    assert ev["facts"][0]["answer_excerpts"]==["الحد عشرة أيام. [1]"]


def test_third_vote_never_chooses_more_favorable_outcome():
    a=[atom("A","Correct"),atom("B","Other")]
    good=review(verdict("A","present",[1]),verdict("B","present",[2]))
    partial=review(verdict("A","present",[1]),verdict("B","missing",[]))
    j=Judge(good,partial,partial)
    ev=evaluate({"question":"q"},sample("Correct\nOther"),a,j)
    assert ev["status"]=="judged" and ev["correctness"] and not ev["answer_accuracy"]
    assert ev["completeness"]==.5 and len(j.calls)==3


def test_unresolved_not_false_or_false_positive():
    a=[atom("A","Correct"),atom("B","Other")]
    j=Judge(review(verdict("A","present",[1]),verdict("B","present",[2])),
            review(verdict("A","present",[1]),verdict("B","missing",[])),
            review(verdict("A","missing",[]),verdict("B","present",[2])))
    ev=evaluate({"question":"q"},sample("Correct\nOther"),a,j)
    assert ev["status"]=="needs_review" and ev["answer_accuracy"] is None
    s=summary([{"expected_status":"answerable","judge":ev}])
    assert s["answer_accuracy"]==0 and s["needs_review"]==1 and s["correctness"] is None


def test_numeric_values_and_invalid_witness():
    assert value_present("10","١٠ أيام")
    assert value_present("1250","1,250 دينار")
    assert not value_present("10","110 أيام")
    assert not value_present("10","معلومة [10]")
    assert value_present("عشر ساعات","عشر ساعاتٍ")
    r=review(verdict("A","present",[1]))
    a=[atom("A","Ten days",[["10","ten"]])]
    ev=evaluate({"question":"q"},sample("11 days."),a,Judge(r))
    assert ev["status"]=="needs_review" and all(not x["valid"] for x in ev["passes"])
    ev=evaluate({"question":"q"},sample("10 days."),a,Judge(review(verdict("A","present",[99]))))
    assert ev["status"]=="needs_review"


def test_answerable_refusal_has_no_protocol_error():
    ev=evaluate({"question":"What is the amount?"},sample("Not enough evidence.",None),
                [atom("A","Expected amount")],
                Judge(review(verdict("A","missing",[]),abstain=True,claims=False,ab_ids=[1])))
    assert ev["status"]=="judged" and not ev["answer_accuracy"] and ev["faithfulness"]


def test_contextual_abstention_supported_vs_unsupported():
    q={"question":"What is missing amount?","expected_status":"unanswerable"}
    j=Judge(review(abstain=True,claims=True,ab_ids=[1]))
    good=evaluate(q,sample("The rule mentions forms but not amount.","The rule mentions forms."),[],j)
    bad=evaluate(q,sample("The rule mentions forms but not amount.",None),[],j)
    assert good["answer_accuracy"] and not bad["answer_accuracy"]


def test_incorrect_number_and_omission_distinguished():
    q={"question":"q"}
    a=[atom("A","Correct"),atom("B","Other")]
    j=Judge(review(verdict("A","present",[1]),verdict("B","incorrect",[2]),error=True,faithful=False))
    ev=evaluate(q,sample("Correct\nWrong"),a,j)
    assert ev["completeness"]==.5 and not ev["correctness"] and not ev["faithfulness"]


def test_content_vs_grounding():
    a=[atom("A","Correct")]
    j=Judge(review(verdict("A","present",[1]),faithful=False))
    ev=evaluate({"question":"q"},sample("Correct",None),a,j)
    assert ev["answer_accuracy"] and ev["correctness"] and not ev["faithfulness"]


def test_rubric_identity(tmp_path):
    b=tmp_path/"b.json"
    b.write_text(json.dumps({"questions":[{"id":"q"}]}))
    r=tmp_path/"r.json"
    r.write_text(json.dumps({"version":"v","benchmark_sha256":hashlib.sha256(b.read_bytes()).hexdigest(),
                            "questions":[{"id":"q","expected_status":"answerable","atoms":[atom("a","criterion")]}]}))
    atoms,meta=load_rubric(r,b)
    assert atoms["q"][0].id=="a"
    b.write_text(b.read_text()+" ")
    with pytest.raises(ValueError,match="SHA-256"):load_rubric(r,b)


def test_reference_not_sent_and_exact_answer_binding(tmp_path):
    result=sample("Answer")
    ref={"benchmark_sha256":"b","rubric_sha256":"r","description":"review",
         "rows":[{"id":"q","result_sha256":digest_json(result),"states":{"A":"present"},
                  "expected":{"answer_accuracy":True},"note":"reference"}]}
    p=tmp_path/"ref.json"; p.write_text(json.dumps(ref))
    row={"id":"q","result":result,"judge":{"status":"judged","answer_accuracy":True,
                                         "facts":[{"id":"A","state":"present"}]}}
    assert not compare_review([row],p,{"benchmark_sha256":"b","sha256":"r"})["disagreements"]
    row["result"]["answer"]="changed"
    with pytest.raises(ValueError,match="exact archived"):compare_review([row],p,{"benchmark_sha256":"b","sha256":"r"})


def test_calibration_set_expected_values_and_metric_math():
    cases=json.loads((DATA/"judge_v4_challenge_16.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases)==16 and len({c["id"] for c in cases})==16
    rows=[]
    for c in cases:
        # Oracle/mock validates scoring plumbing, not live judge reliability.
        answer=c["answer"]
        from evaluation.fact_judge import answer_spans
        ids=[s["span_id"] for s in answer_spans(answer)]
        votes=[verdict(a["id"],c["expected_states"][a["id"]],ids if c["expected_states"][a["id"]]!="missing" else []) for a in c["atoms"]]
        abstain=c["id"] in ("J07","J08","J14")
        claims=c["id"] not in ("J07","J14")
        r=review(*votes,error=c["id"] in ("J03","J05","J09","J11","J16"),
                 faithful=c["expected"]["faithfulness"],abstain=abstain,claims=claims,
                 ab_ids=ids if abstain else [])
        j=Judge(r)
        actual=evaluate(c,fixture_result(c),c["atoms"],j)
        assert actual["status"]=="judged",c["id"]
        assert all(actual[k]==v for k,v in c["expected"].items()),c["id"]
        assert "expected" not in j.calls[0]["payload"]
        rows.append({"id":c["id"],"expected":c["expected"],"judge":actual,"exact_match":True})
    metrics=calibration_summary(rows)
    assert metrics["exact_case_agreement"]==1 and not metrics["false_positives"] and not metrics["false_negatives"]


def test_rejudge_v4_cli_only_scores_preserved_answers(tmp_path,monkeypatch):
    import sys
    from evaluation import rejudge_v4
    b=tmp_path/"benchmark.json"
    b.write_text(json.dumps({"questions":[{"id":"q","question":"Question","category":"direct"}]}))
    bhash=hashlib.sha256(b.read_bytes()).hexdigest()
    rub=tmp_path/"rubric.json"
    rub.write_text(json.dumps({"benchmark_sha256":bhash,"version":"v","questions":[
        {"id":"q","expected_status":"answerable","atoms":[atom("A","Correct")]}]}))
    archive=tmp_path/"archive.json"
    original={"benchmark_sha256":bhash,"summary":{"selected_recall":1,"judge_correct":0},
              "rows":[{"id":"q","question":"Question","result":sample("Correct"),"judge":{"correct":False}}]}
    archive.write_text(json.dumps(original))
    before=archive.read_bytes()
    out=tmp_path/"output.json"
    judge=Judge(review(verdict("A","present",[1])))
    monkeypatch.setattr(rejudge_v4,"models",lambda _: (judge,judge))
    monkeypatch.setattr(sys,"argv",["rejudge_v4","--benchmark",str(b),"--rubric",str(rub),
                "--input",str(archive),"--output",str(out),"--judge-provider","mock","--judge-model","mock"])
    rejudge_v4.main()
    new=json.loads(out.read_text(encoding="utf-8"))
    assert archive.read_bytes()==before and new["v4_complete"]
    assert len(judge.calls)==2 and new["rows"][0]["result"]==original["rows"][0]["result"]
    assert new["summary"]["selected_recall"]==1 and "judge_correct" not in new["summary"]
    assert new["previous_summary"]["judge_correct"]==0
    assert new["summary"]["evaluation"]["answer_accuracy"]==1
