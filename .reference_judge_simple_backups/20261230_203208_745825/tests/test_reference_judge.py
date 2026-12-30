import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from evaluation import reference_judge as j
from evaluation.reference_provider import ReferenceProvider, JudgeResponseError

DATA=Path(__file__).resolve().parents[1]/"data/evaluation_rubrics"
CASES=json.loads((DATA/"v6_3_judge_calibration_30.json").read_bytes())["cases"]
BY_ID={c["id"]:c for c in CASES}

class Fake:
    def __init__(self,c,g):
        self.responses=[c,g];self.calls=[]
    def generate_structured(self,**kw):
        self.calls.append(kw)
        v=self.responses.pop(0)
        if isinstance(v,Exception):raise v
        return SimpleNamespace(data=v,raw_text=json.dumps(v,ensure_ascii=False))

def witnesses(case):
    return [{"span_id":s["span_id"],"answer_quote":s["text"]} for s in j.answer_spans(case["result"]["answer"])]

def mock(case):
    gold=case["gold"];states=case["expected_states"];expected=case["expected"]
    un=gold["expected_status"]=="unanswerable"
    w=witnesses(case)
    c={"additional_errors":[],"substantive_claims":expected["faithfulness"] is not None,"review_reason":""}
    if un:
        c.update(target_witnesses=w,target_disposition="refusal" if expected["answer_accuracy"] else "guess",reason="fixture target classification")
    else:
        c["facts"]=[{"id":i,"state":s,"answer_witnesses":[] if s=="missing" else w,"reason":"fixture"} for i,s in states.items()]
    ids=[x["evidence_id"] for x in case["result"]["citations"]]
    state="not_applicable" if expected["faithfulness"] is None else "supported" if expected["faithfulness"] else "unsupported"
    g={"sentences":[{**x,"state":state,"evidence_ids":ids if expected["faithfulness"] else [],"question_only":False,"reason":"fixture"} for x in w],"review_reason":""}
    return c,g

@pytest.mark.parametrize("case",CASES,ids=[c["id"] for c in CASES])
def test_scoring_and_isolation(case):
    c,g=mock(case);judge=Fake(c,g);gold=case["gold"]
    out=j.evaluate(gold,case["result"],gold,judge)
    assert out["status"]=="judged",out
    assert {k:out[k] for k in j.METRICS}==case["expected"]
    assert len(judge.calls)==2
    assert set(judge.calls[0]["payload"])=={"QUESTION","GOLD_REFERENCE","CANDIDATE_ANSWER_SPANS"}
    assert set(judge.calls[1]["payload"])=={"QUESTION","CANDIDATE_ANSWER_SPANS","VERIFIED_CITED_EVIDENCE"}
    assert judge.calls[0]["response_model"] is (j.UnanswerableContent if gold["expected_status"]=="unanswerable" else j.Content)
    assert out["reviews"]["content"]["raw_response"]
    assert {f["id"]:f["state"] for f in out["reviews"]["content"]["verdict"]["facts"]}==case["expected_states"]

def test_invalid_witness_no_retry_and_raw_preserved():
    case=CASES[0];c,g=mock(case);c["facts"][0]["answer_witnesses"][0]["span_id"]=999;judge=Fake(c,g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review" and out["answer_accuracy"] is None and len(judge.calls)==2
    assert "999" in out["reviews"]["content"]["raw_response"]

def test_provider_error_no_retry():
    case=CASES[0];c,g=mock(case);judge=Fake(RuntimeError("timeout"),g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review" and len(judge.calls)==2

def test_invalid_citations_cannot_support():
    case=copy.deepcopy(CASES[0]);c,g=mock(case)
    case["result"]["citations"][0]["quotes"]=["not in window"]
    assert j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))["status"]=="needs_review"

def test_contradiction_without_reference_routes_review():
    case=CASES[0];c,g=mock(case);g["sentences"][0]["state"]="contradicted"
    assert j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))["status"]=="needs_review"

def test_split_question_disjoint_and_summary_denominators():
    dev={c["gold"]["id"] for c in CASES if c["split"]=="dev"};test={c["gold"]["id"] for c in CASES if c["split"]=="test"}
    assert len(CASES)==30 and len(dev)==5 and len(test)==10 and not dev&test
    row={"expected_status":"answerable","judge":{"status":"needs_review"}}
    s=j.summary([row]);assert s["answer_accuracy"]==0 and s["correctness"] is None and s["needs_review"]==1

def test_additional_error_cannot_pass_accuracy():
    case=CASES[0];c,g=mock(case)
    c["additional_errors"]=[{"answer_witnesses":witnesses(case),"reference_ids":[case["gold"]["reference_passages"][0]["id"]],"reason":"material error"}]
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["correctness"] is False and out["completeness"]==1 and out["answer_accuracy"] is False

def test_exact_quote_rejects_reference_substitution_content_and_grounding():
    case=BY_ID["V63-D06-B"];c,g=mock(case)
    paid=BY_ID["V63-D06-A"]["result"]["answer"]
    c["facts"][0]["answer_witnesses"]=[{"span_id":1,"answer_quote":paid}]
    c["facts"][0]["state"]="present"
    g["sentences"][0].update(answer_quote=paid,state="supported",evidence_ids=[case["result"]["citations"][0]["evidence_id"]])
    judge=Fake(c,g);out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review" and len(judge.calls)==2
    assert "quote mismatch" in out["reviews"]["content"]["error"]
    assert "quote mismatch" in out["reviews"]["grounding"]["error"]

def test_sentence_exact_offsets_and_trailing_citations():
    answer="  المبلغ 1.25 دينار. [1][2]\nهل ينطبق؟ نعم؛   لا. [3]\n "
    s=j.answer_spans(answer)
    assert [x["text"] for x in s]==["المبلغ 1.25 دينار. [1][2]","هل ينطبق؟","نعم؛","لا. [3]"]
    assert all(answer[x["start"]:x["end"]]==x["text"] for x in s)
    assert len(j.answer_spans(BY_ID["V63-M02-A"]["result"]["answer"]))==4

def test_ground_every_sentence_and_not_applicable():
    case=BY_ID["V63-M02-A"];c,g=mock(case)
    g["sentences"].pop();out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["status"]=="needs_review" and "One grounding verdict" in out["reviews"]["grounding"]["error"]
    case=BY_ID["V63-U02-A"];c,g=mock(case)
    assert len(g["sentences"])==2 and all(v["state"]=="not_applicable" for v in g["sentences"])
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["abstention_accuracy"] is True and out["faithfulness"] is None

def test_unavailable_schema_no_facts_and_mixed_refusal_fails():
    assert "facts" not in j.UnanswerableContent.model_json_schema()["properties"]
    case=BY_ID["V63-U02-B"];c,g=mock(case)
    c["target_disposition"]="mixed"
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["answer_accuracy"] is False and out["abstention_accuracy"] is False

def test_grounding_aggregates_all_assertions():
    case=CASES[0];c,g=mock(case);g["sentences"][-1].update(state="unsupported",evidence_ids=[])
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["status"]=="judged" and out["answer_accuracy"] is True and out["faithfulness"] is False

def test_empty_candidate():
    case=copy.deepcopy(CASES[0]);case["result"]["answer"]=""
    c,g=mock(case);c["substantive_claims"]=False
    for f in c["facts"]:f.update(state="missing",answer_witnesses=[])
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(c,g))
    assert out["status"]=="judged" and out["answer_accuracy"] is False and out["faithfulness"] is None

def test_single_attempt_adapter_retains_partial_output():
    provider=ReferenceProvider.__new__(ReferenceProvider);provider.model="fixture";provider.client=Mock()
    provider.client.responses.create.return_value=SimpleNamespace(status="incomplete",output_text='{"partial":',usage=SimpleNamespace(input_tokens=30,output_tokens=10))
    with pytest.raises(JudgeResponseError) as exc:
        provider.generate_structured(instructions="",payload={},response_model=j.Content,schema_name="fixture",max_output_tokens=10)
    assert exc.value.raw_response=='{"partial":' and exc.value.usage["total_tokens"]==40
    assert provider.client.responses.create.call_count==1

def test_single_attempt_adapter_malformed_json():
    provider=ReferenceProvider.__new__(ReferenceProvider);provider.model="fixture";provider.client=Mock()
    provider.client.responses.create.return_value=SimpleNamespace(status="completed",output_text='broken JSON',usage=None)
    with pytest.raises(JudgeResponseError) as exc:
        provider.generate_structured(instructions="",payload={},response_model=j.Content,schema_name="fixture",max_output_tokens=10)
    assert exc.value.raw_response=="broken JSON"
    assert provider.client.responses.create.call_count==1


def test_unavailable_guess_reason_is_not_review():
    case=BY_ID["V63-U02-B"];c,g=mock(case)
    c["reason"]="The candidate asserts a specific unavailable target as fact."
    c["review_reason"]=""
    judge=Fake(c,g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="judged"
    assert out["answer_accuracy"] is False
    assert out["abstention_accuracy"] is False
    assert out["faithfulness"] is False
    assert out["reviews"]["content"]["verdict"]["reason"]==c["reason"]
    assert len(judge.calls)==2

def test_real_review_request_remains_unresolved():
    case=BY_ID["V63-U02-B"];c,g=mock(case)
    c["review_reason"]="Material ambiguity prevents a reliable decision."
    judge=Fake(c,g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["status"]=="needs_review"
    assert out["answer_accuracy"] is None
    assert len(judge.calls)==2

def test_logical_entailment_supported_without_new_calls():
    # Simulated verdict; tests the protocol and aggregation, not live entailment accuracy.
    case=BY_ID["V63-M02-A"];c,g=mock(case)
    g["sentences"][1]["reason"]="The default rule applies when the stated exception ceases to hold."
    judge=Fake(c,g)
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert out["faithfulness"] is True and out["answer_accuracy"] is True
    assert len(judge.calls)==2
    assert "logically entailed" in judge.calls[1]["instructions"]
    assert "infer a legal conclusion" in judge.calls[1]["instructions"]
