import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from evaluation import reference_judge as j

DATA=Path(__file__).resolve().parents[1]/"data/evaluation_rubrics"
CASES=json.loads((DATA/"v6_3_judge_calibration_30.json").read_bytes())["cases"]

class Fake:
    def __init__(self,c,g):self.responses=[c,g];self.calls=[]
    def generate_structured(self,**kw):
        self.calls.append(kw)
        v=self.responses.pop(0)
        if isinstance(v,Exception):raise v
        return SimpleNamespace(data=v)

def mock(case):
    gold=case["gold"];state=case["expected_states"];expected=case["expected"];un=gold["expected_status"]=="unanswerable"
    c={"facts":[{"id":i,"state":s,"spans":[] if s=="missing" else [1],"reason":"fixture"} for i,s in state.items()],"additional_errors":[],"abstention_spans":[1] if un and expected["answer_accuracy"] else [],"guesses_requested_target":bool(un and not expected["answer_accuracy"]),"substantive_claims":expected["faithfulness"] is not None,"review_reason":""}
    ids=[x["evidence_id"] for x in case["result"]["citations"]]
    g={"state":"not_applicable" if expected["faithfulness"] is None else "supported" if expected["faithfulness"] else "unsupported","spans":[] if expected["faithfulness"] is None else [1],"evidence_ids":ids if expected["faithfulness"] else [],"question_only":False,"reason":"fixture","review_reason":""}
    return c,g

@pytest.mark.parametrize("case",CASES,ids=[c["id"] for c in CASES])
def test_scoring_and_isolation(case):
    c,g=mock(case);judge=Fake(c,g);gold=case["gold"]
    out=j.evaluate(gold,case["result"],gold,judge)
    assert out["status"]=="judged",out
    assert {k:out[k] for k in j.METRICS}==case["expected"]
    assert len(judge.calls)==2
    assert "cited_evidence" not in judge.calls[0]["payload"]
    assert set(judge.calls[1]["payload"])=={"question","answer_spans","cited_evidence"}

def test_invalid_witness_no_retry():
    case=CASES[0];c,g=mock(case);c["facts"][0]["spans"]=[999];judge=Fake(c,g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review" and out["answer_accuracy"] is None and len(judge.calls)==2

def test_provider_error_no_retry():
    case=CASES[0];c,g=mock(case);judge=Fake(RuntimeError("timeout"),g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review" and len(judge.calls)==2

def test_invalid_citations_cannot_support():
    import copy
    case=copy.deepcopy(CASES[0]);c,g=mock(case)
    case["result"]["citations"][0]["quotes"]=["not in window"]
    assert j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))["status"]=="needs_review"

def test_contradiction_without_reference_routes_review():
    case=CASES[0];c,g=mock(case);g["state"]="contradicted"
    assert j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))["status"]=="needs_review"

def test_split_question_disjoint_and_summary_denominators():
    dev={c["gold"]["id"] for c in CASES if c["split"]=="dev"};test={c["gold"]["id"] for c in CASES if c["split"]=="test"}
    assert len(CASES)==30 and len(dev)==5 and len(test)==10 and not dev&test
    row={"expected_status":"answerable","judge":{"status":"needs_review"}}
    s=j.summary([row]);assert s["answer_accuracy"]==0 and s["correctness"] is None and s["needs_review"]==1

def test_additional_error_cannot_pass_accuracy():
    case=CASES[0];c,g=mock(case);c["additional_errors"]=[{"spans":[1],"reference_ids":[case["gold"]["reference_passages"][0]["id"]],"reason":"material error"}]
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["correctness"] is False and out["completeness"]==1 and out["answer_accuracy"] is False

def test_single_attempt_adapter():
    from evaluation.reference_provider import ReferenceProvider
    from unittest.mock import Mock
    provider=ReferenceProvider.__new__(ReferenceProvider);provider.model="fixture";provider.client=Mock()
    provider.client.responses.create.return_value=SimpleNamespace(status="incomplete",output_text="")
    with pytest.raises(ValueError):provider.generate_structured(instructions="",payload={},response_model=j.Content,schema_name="fixture",max_output_tokens=10)
    assert provider.client.responses.create.call_count==1
