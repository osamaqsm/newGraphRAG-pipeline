"""Issue completion is not equivalent to a personal applicability assessment."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from app.generation.answer_status import IssueAssessment,finalize_status
from app.retrieval.query_planner import Issue
from app.generation.answer_generator import AnswerDraft
from app.generation.citation_verifier import verify_claims
from app.retrieval.evidence_ranking import EvidenceSelection
from app.config import Settings

def issue(kind):
    return Issue(issue="request",question_type=kind,semantic_query="request",lexical_query="request",
                 legal_intent="",provided_facts=[],constraints=[],required_evidence=[])

def assessment(kind="complete",applicability="informational",missing=(),caveats=(),issue_id="I1"):
    return IssueAssessment(issue_id=issue_id,completion=kind,applicability=applicability,
                           missing=list(missing),caveats=list(caveats))

def run(kind,verdict,claims=True,rejected=()):
    return finalize_status({"I1":issue(kind)},[SimpleNamespace(issue_id="I1")] if claims else [],
                           list(rejected),[verdict] if verdict else [],False)

def test_info_complete_with_nonblocking_caveats_and_undetermined_draft():
    assert run("informational",assessment(applicability="undetermined",caveats=["Only supplied text.","Only supplied text."]))[:4]==(
        "answered","informational",[],["Only supplied text."])

@pytest.mark.parametrize("kind",["informational","applicability","calculation"])
def test_required_gap_blocks_complete(kind):
    assert run(kind,assessment(applicability="applicable",missing=["Material missing evidence"]))[0]=="partial"

def test_case_needs_supported_applicability():
    assert run("applicability",assessment(applicability="undetermined"))[0]=="partial"
    assert run("applicability",assessment(applicability="not_applicable"))[0]=="answered"
    assert run("applicability",assessment(applicability="applicable"))[0]=="answered"

def test_calculation_needs_result_not_just_formula():
    assert run("calculation",assessment(kind="partial",missing=["Required numeric input"]))[0]=="partial"
    assert run("calculation",assessment())[0]=="answered"

def test_missing_verdict_or_claim_cannot_be_complete():
    assert run("informational",None)[0]=="partial"
    assert run("informational",assessment(),claims=False)[0]=="insufficient_evidence"

def test_rejected_claim_never_becomes_complete():
    assert run("informational",assessment(),rejected=[{"issue_id":"I1","claim_id":"C2"}])[0]=="partial"

def test_mixed_requests_need_all_issues():
    issues={"I1":issue("informational"),"I2":issue("applicability")}
    claims=[SimpleNamespace(issue_id=x) for x in issues]
    status,_,_,_,details=finalize_status(issues, claims, [], [
        assessment(),assessment(applicability="undetermined",issue_id="I2")], False)
    assert status=="partial"
    assert [x["completion"] for x in details]==["complete","partial"]

def test_captured_pilot_result_replay():
    # Actual previous answer/quotes preserved; emulate the revised audit, not a live model call.
    d=json.loads((Path(__file__).resolve().parents[1]/"data/runs/pilot_v1.0_answer.json").read_text(encoding="utf-8"))
    r=d["retrieval"];assert d["status"]=="partial"
    issues={"I1":Issue.model_validate({**r["plan"]["atomic_issues"][0],"question_type":"informational"})}
    selection=EvidenceSelection.model_validate(r["selection"])
    selected=[{"evidence_id":x["alias"],"text":x["evidence"]["text"]} for x in r["selected"]]
    by_number={c["citation"]:next(x["alias"] for x in r["selected"] if x["evidence"]["id"]==c["evidence_id"]) for c in d["citations"]}
    quotes={c["citation"]:iter(c["quotes"]) for c in d["citations"]}
    claims=[{k:v for k,v in c.items() if k!="citations"} | {"supporting_quotes":[{"evidence_id":by_number[n],"quote":next(quotes[n])} for n in c["citations"]]} for c in d["claims"]]
    draft=AnswerDraft.model_validate({"claims":claims,"applicability":d["applicability"],"limitations":d["limitations"]})
    class MockAudit:
        def generate_structured(self,**kw):
            p=kw["payload"]
            assert p["issues"][0]["question_type"]=="informational"
            assert p["draft_observations"] and p["selection_observations"]["issues"][0]["missing"]
            return SimpleNamespace(data={"verdicts":[{"claim_id":c["claim_id"],"supported":True,"reason":"mock replay"} for c in p["claims"]],
                "issue_assessments":[assessment(caveats=["المجموعة جزئية ولا تثبت السريان الحالي."]).model_dump()]})
    accepted,rejected,assessments=verify_claims(d["question"],issues,draft,selected,selection,MockAudit(),Settings())
    assert len(accepted)==5 and not rejected
    status,applicability,missing,caveats,_=finalize_status(issues,accepted,rejected,assessments,True)
    assert (status,applicability,missing)==("answered","informational",[])
    assert len(caveats)==1
