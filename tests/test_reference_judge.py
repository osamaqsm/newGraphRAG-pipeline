import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from evaluation import reference_judge as j
from evaluation.calibrate_reference_judge import compare
from evaluation.reference_provider import ReferenceProvider, JudgeResponseError

DATA = Path(__file__).resolve().parents[1] / "data/evaluation_rubrics"
CASES = json.loads((DATA / "v6_3_judge_calibration_30.json").read_bytes())["cases"]
BY_ID = {c["id"]: c for c in CASES}

class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []
    def generate_structured(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(data=self.reply, raw_text=json.dumps(self.reply, ensure_ascii=False))

def mock_reply(case):
    e=case["expected"];states=case["expected_states"]
    grade=None if e["correctness"] is None else (2 if e["answer_accuracy"] else 1 if e["correctness"] else 0)
    return {
        "correctness_grade":grade,
        "faithfulness_grade":None if e["faithfulness"] is None else 2 if e["faithfulness"] else 0,
        "missing_required_facts":[k for k,v in states.items() if v=="missing"],
        "incorrect_required_facts":[k for k,v in states.items() if v=="incorrect"],
        "correct_abstention":e["abstention_accuracy"],
        "reason_ar":"حكم محاكى للاختبار فقط",
    }

@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_frozen_metrics_mapping_and_one_call(case):
    # These are synthetic verdicts, not live model judgments or accuracy estimates.
    judge=Fake(mock_reply(case));gold=case["gold"]
    out=j.evaluate(gold,case["result"],gold,judge)
    assert out["status"]=="judged",out
    assert {k:out[k] for k in j.METRICS}==case["expected"]
    assert compare(case,out)==[]
    assert len(judge.calls)==1
    assert judge.calls[0]["payload"]["generated_answer"]==case["result"]["answer"]
    assert set(judge.calls[0]["payload"])=={"question","expected_status","required_facts","reference_answer","reference_passages","verified_cited_evidence","generated_answer"}
    assert out["review"]["raw_response"]
    assert not {"answer_spans","question_only","review_reason"} & set(j.SimpleVerdict.model_json_schema()["properties"])

def test_unknown_and_duplicate_required_fact_ids_are_not_silently_accepted():
    case=CASES[0]
    for missing,incorrect in [(["UNKNOWN"],[]),(["F1"],["F1"]),(["F1","F1"],[])]:
        data=mock_reply(case);data.update(missing_required_facts=missing,incorrect_required_facts=incorrect)
        judge=Fake(data);out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
        assert out["status"]=="needs_review" and len(judge.calls)==1
        assert "Required-fact lists" in out["review"]["error"]
        assert out["review"]["raw_response"]

def test_no_extra_call_after_transport_error():
    case=CASES[0];judge=Fake(RuntimeError("timeout"))
    out=j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert len(judge.calls)==1 and out["status"]=="needs_review"
    assert out["answer_accuracy"] is None

def test_invalid_citation_excluded_whole_answer_retained():
    case=copy.deepcopy(CASES[0]);case["result"]["citations"][0]["quotes"]=["not in window"]
    judge=Fake(mock_reply(case));j.evaluate(case["gold"],case["result"],case["gold"],judge)
    assert judge.calls[0]["payload"]["verified_cited_evidence"]==[]
    assert judge.calls[0]["payload"]["generated_answer"]==case["result"]["answer"]
    assert judge.calls[0]["payload"]["reference_passages"]

def test_minor_unsupported_claim_not_full_faithfulness():
    case=CASES[0];data=mock_reply(case);data["faithfulness_grade"]=1
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(data))
    assert out["faithfulness"] is False and out["answer_accuracy"] is True
    assert out["review"]["verdict"]["faithfulness_grade"]==1

def test_partial_grade_not_full_answer_even_with_empty_missing_list():
    case=CASES[0];data=mock_reply(case);data["correctness_grade"]=1
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(data))
    assert out["correctness"] is True and out["answer_accuracy"] is False

def test_disallowed_abstention_field_is_a_protocol_failure():
    case=BY_ID["V63-U02-A"];data=mock_reply(case);data["correct_abstention"]=None
    out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(data))
    assert out["status"]=="needs_review" and out["answer_accuracy"] is None

def test_pure_refusal_and_contextual_refusal():
    for id,faith in [("V63-U02-A",None),("V63-U04-A",True)]:
        case=BY_ID[id];out=j.evaluate(case["gold"],case["result"],case["gold"],Fake(mock_reply(case)))
        assert out["abstention_accuracy"] is True and out["faithfulness"] is faith

def test_split_and_frozen_denominators():
    dev={c["gold"]["id"] for c in CASES if c["split"]=="dev"}
    test={c["gold"]["id"] for c in CASES if c["split"]=="test"}
    assert len(CASES)==30 and len(dev)==5 and len(test)==10 and not dev & test
    row={"expected_status":"answerable","judge":{"status":"needs_review"}}
    out=j.summary([row])
    assert out["answer_accuracy"]==0 and out["correctness"] is None and out["needs_review"]==1

def test_single_attempt_adapter_retains_partial_output():
    provider=ReferenceProvider.__new__(ReferenceProvider);provider.model="fixture";provider.client=Mock()
    provider.client.responses.create.return_value=SimpleNamespace(status="incomplete",output_text='{"partial":',usage=SimpleNamespace(input_tokens=30,output_tokens=10))
    with pytest.raises(JudgeResponseError) as exc:
        provider.generate_structured(instructions="",payload={},response_model=j.SimpleVerdict,schema_name="fixture",max_output_tokens=10)
    assert exc.value.raw_response=='{"partial":' and exc.value.usage["total_tokens"]==40
    assert provider.client.responses.create.call_count==1

def test_single_attempt_adapter_malformed_json():
    provider=ReferenceProvider.__new__(ReferenceProvider);provider.model="fixture";provider.client=Mock()
    provider.client.responses.create.return_value=SimpleNamespace(status="completed",output_text="broken JSON",usage=None)
    with pytest.raises(JudgeResponseError) as exc:
        provider.generate_structured(instructions="",payload={},response_model=j.SimpleVerdict,schema_name="fixture",max_output_tokens=10)
    assert exc.value.raw_response=="broken JSON"
    assert provider.client.responses.create.call_count==1

def test_combined_calibration_cli_keeps_group_comparison(tmp_path,monkeypatch):
    import sys
    from evaluation import calibrate_reference_judge as cli
    from evaluation.fact_judge import _cited_windows
    class Provider:
        instances=[]
        def __init__(self,*a):
            self.calls=[];self.__class__.instances.append(self)
        def generate_structured(self,**kw):
            self.calls.append(kw)
            case=next(c for c in CASES if c["gold"]["question"]==kw["payload"]["question"] and c["result"]["answer"]==kw["payload"]["generated_answer"] and [e for e in _cited_windows(c["result"]) if e["citation_verified"]]==kw["payload"]["verified_cited_evidence"])
            data=mock_reply(case);return SimpleNamespace(data=data,raw_text=json.dumps(data,ensure_ascii=False))
        def close(self):pass
    monkeypatch.setattr(cli,"ReferenceProvider",Provider)
    monkeypatch.setattr(cli,"Settings",lambda:None)
    output=tmp_path/"simple.json"
    monkeypatch.setattr(sys,"argv",["calibrate_reference_judge","--cases",str(DATA/"v6_3_judge_calibration_30.json"),"--split","all","--output",str(output),"--judge-model","fake"])
    cli.main()
    report=json.loads(output.read_bytes())
    assert report["complete"] and report["summary"]["exact_agreement"]==1
    assert report["summary_by_split"]["dev"]["cases"]==10
    assert report["summary_by_split"]["test"]["cases"]==20
    assert len(Provider.instances[0].calls)==30
