"""Offline regressions for observed failure classes, on generic toy RDF/claims."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from app.config import Settings
from app.generation.quote_matching import match_original_quote
from app.generation.answer_generator import AnswerDraft
from app.generation.citation_verifier import verify_claims
from app.generation.answer_repair import repair_if_needed
from app.generation.answer_status import finalize_status
from app.retrieval.evidence_ranking import EvidenceSelection,select_evidence
from app.retrieval.query_planner import Issue,Plan
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import make_vectors,MemoryConceptIndex,index_identity
from app.pipeline import LegalGraphRAG
from evaluation.fact_judge import judge_answer,explicit_equation_result
from evaluation.provenance import validate_paths
from test_pipeline import toy,HashEmbedder,MockLLM


def issue(kind="informational"):
    return Issue(issue="request",question_type=kind,semantic_query="request",lexical_query="request",
                 legal_intent="",provided_facts=[],constraints=[],required_evidence=[])


def reply(data):
    return SimpleNamespace(data=data)


class Fixed:
    def __init__(self,data):self.data=data
    def generate_structured(self,**kwargs):return reply(self.data)


def test_reconcile_redundant_selection_only_from_shortlist():
    limited=[(i,object(),{"evidence_id":i}) for i in ("E1","E2","E3")]
    data={"selected_evidence_ids":["E1","E3"],
          "issues":[{"issue_id":"I1","evidence_ids":["E1","E2","E2"],"missing":[]}]}
    out=select_evidence("request",{"I1":issue()},limited,Fixed(data),Settings())
    assert out.selected_evidence_ids==["E1","E2"]
    assert out.issues[0].evidence_ids==["E1","E2"]
    data["issues"][0]["evidence_ids"].append("INVENTED")
    with pytest.raises(ValueError,match="invented"):select_evidence("request",{"I1":issue()},limited,Fixed(data),Settings())


@pytest.mark.parametrize("quote,source,expected",[
    ("من المصاب","ثبت من. المصاب نص آخر","من. المصاب"),
    ("five days","within five\n days only","five\n days"),
    ("دفع 15","دفع 1.5",""),
    ("لا يجوز","يجوز",""),
    ("within six days","within five days",""),
    ("من المصاب","من. المصاب ثم من، المصاب",""),
])
def test_quote_repair_is_exact_conservative(quote,source,expected):
    value=match_original_quote(quote,source)
    assert value==expected if expected else value is None
    if value:assert value in source


def make_case(kind="calculation",text="The rate is 75 percent."):
    issues={"I1":issue(kind)};plan=Plan(language="en",atomic_issues=list(issues.values()))
    selection=EvidenceSelection(selected_evidence_ids=["E1"],issues=[{"issue_id":"I1","evidence_ids":["E1"],"missing":[]}])
    selected=[{"evidence_id":"E1","text":text}]
    draft=AnswerDraft.model_validate({"claims":[{"claim_id":"C1","issue_id":"I1","text":"The rate is 75 percent.",
        "supporting_quotes":[{"evidence_id":"E1","quote":text}]}],"applicability":"applicable","limitations":[]})
    return issues,plan,selection,selected,draft


def audit(claims,checks=(),complete=True):
    return {"verdicts":[{"claim_id":c.claim_id,"supported":True,"reason":"mock"} for c in claims],
            "issue_assessments":[{"issue_id":"I1","completion":"complete" if complete else "partial",
                "applicability":"applicable","missing":[],"caveats":[]}],
            "calculation_checks":list(checks)}


def test_calculation_cannot_be_complete_without_witnessed_output():
    issues,_,selection,selected,draft=make_case()
    check={"issue_id":"I1","result_claim_id":"C1","result_excerpt":"18 dinars","correct":True,"reason":"mock"}
    a,r,v=verify_claims("Calculate 75% of 24",issues,draft,selected,selection,Fixed(audit(draft.claims,[check])),Settings())
    assert finalize_status(issues,a,r,v,False)[0]=="partial"
    draft.claims[0].text="The result is 18 dinars (24 × 0.75)."
    a,r,v=verify_claims("Calculate 75% of 24",issues,draft,selected,selection,Fixed(audit(draft.claims,[check])),Settings())
    assert finalize_status(issues,a,r,v,False)[0]=="answered"


def test_repair_preserves_existing_claims_and_reaudits_same_evidence():
    issues,plan,selection,selected,draft=make_case()
    initial=verify_claims("Calculate 75% of 24",issues,draft,selected,selection,Fixed(audit(draft.claims)),Settings())
    class RepairMock:
        def __init__(self):self.stages=[]
        def generate_structured(self,**kw):
            self.stages.append(kw["schema_name"])
            p=kw["payload"]
            if kw["schema_name"]=="grounded_legal_claims":
                assert p["repair_context"]["incomplete_issue_ids"]==["I1"]
                assert p["selected_evidence"]==selected
                return reply({"claims":[{"claim_id":"C1","issue_id":"I1","text":"The result is 18 dinars (24 × 0.75).",
                    "supporting_quotes":[{"evidence_id":"E1","quote":"The rate is 75 percent."}]}],"applicability":"applicable","limitations":[]})
            assert kw["schema_name"]=="legal_claim_verification"
            assert {x["claim_id"] for x in p["claims"]}=={"C1","repair-1"}
            check={"issue_id":"I1","result_claim_id":"repair-1","result_excerpt":"18 dinars","correct":True,"reason":"mock"}
            return reply(audit([SimpleNamespace(**c) for c in p["claims"]],[check]))
    llm=RepairMock()
    a,r,v,info=repair_if_needed("Calculate 75% of 24",plan,issues,draft,selected,selection,llm,Settings(),False,*initial)
    assert info["adopted"] and len(a)==2 and not r
    assert finalize_status(issues,a,r,v,False)[0]=="answered"
    assert len(llm.stages)==2


def test_failed_repair_preserves_original():
    issues,plan,selection,selected,draft=make_case()
    init=verify_claims("Calculate 75% of 24",issues,draft,selected,selection,Fixed(audit(draft.claims)),Settings())
    class Failed:
        def generate_structured(self,**kw):raise RuntimeError("mock provider failure")
    a,r,v,info=repair_if_needed("Calculate 75% of 24",plan,issues,draft,selected,selection,Failed(),Settings(),False,*init)
    assert (a,r,v)==init and info["outcome"]=="repair_failed"


def test_paired_semantic_disablement_preserves_same_seeds_and_cache(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path)
    s=Settings(_env_file=None,index_backend="memory",evidence_ranking_mode="graph_only",paired_semantic_ablation=True)
    st=GraphStore(g,p,s);emb=HashEmbedder();vs=make_vectors(st,emb)
    calls=[]
    def fixed_seeds(index,issue,vector,settings):
        calls.append(1);return [(u("rule1"),1.)],{"seed_scores":{u("rule1"):1.}}
    monkeypatch.setattr("app.pipeline.link_concepts",fixed_seeds)
    model=LegalGraphRAG(s,st,MemoryConceptIndex(st,vs),vs,emb,MockLLM())
    result=model.ask("Can qualified applicants receive a grant?",True)
    paired=result["retrieval"]["diagnostics"]["paired_semantic_ablation"]
    assert len(calls)==1 and paired["same_plan_and_seeds"]
    assert u("p2") in paired["with_semantic"]["shortlist_source_uris"]
    assert u("p2") not in paired["without_semantic"]["shortlist_source_uris"]
    assert u("p1") in paired["without_semantic"]["shortlist_source_uris"]
    assert all(validate_paths(st,result).values())
    off=s.model_copy(update={"semantic_traversal_enabled":False,"paired_semantic_ablation":False})
    assert index_identity(st,s,emb.name)==index_identity(st,off,emb.name)
    direct=LegalGraphRAG(off,st,MemoryConceptIndex(st,vs),vs,emb,MockLLM()).ask("Can qualified applicants receive a grant?",True)
    assert all(step["kind"] not in {"semantic","legal_dependency"} for x in direct["retrieval"]["candidate_pool"] for path in x["paths"] for step in path["steps"])
    assert all(validate_paths(st,direct,False).values())
    bad=deepcopy(result);bad["citations"][0]["paths"][0]["steps"][0]["predicate"]="invented"
    assert validate_paths(st,bad)["graph_provenance_valid"] is False
    empty=deepcopy(result);empty["citations"]=[]
    assert validate_paths(st,empty)["graph_provenance_valid"] is None


@pytest.mark.parametrize("answer,witness,present",[
    ("Use a rate of 75% and a wage of 24.","Use a rate of 75% and a wage of 24.",False),
    ("Use a rate of 75% and a wage of 24.","18 dinars",False),
    ("The result is 18 dinars.","The result is 18 dinars.",True),
    ("النتيجة ١٨ دينارًا.","النتيجة ١٨ دينارًا.",True),
    ("The calculation formula applies [18].","The calculation formula applies [18].",False),
])
def test_judge_cannot_credit_missing_equation_result(answer,witness,present):
    q={"question":"Calculate the payment","required_facts":["The payment = 24 × 75% = 18 dinars."]}
    result={"answer":answer,"status":"answered","claims":[{"text":answer}],"citations":[{"evidence_id":"x","quotes":["rate 75%"]}]}
    mock=Fixed({"facts":[{"fact_id":1,"status":"complete","answer_span_ids":[1 if witness in answer else 999],"missing_material_parts":[],"reason":"mock"}],
                "material_error":False,"faithful":True,"correct_abstention":False,"abstention_span_ids":[],"reason":"mock"})
    j=judge_answer(q,result,mock)
    assert j["correct"] is present
    assert j["facts"][0]["present"] is present
