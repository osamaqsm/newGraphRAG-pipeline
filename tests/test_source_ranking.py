"""Opt-in source ordering and matched evaluation (no external services)."""
from dataclasses import replace
import json
import sys
import pytest

from app.config import Settings
from app.knowledge_graph.models import Candidate, EvidenceUnit, Path
from app.retrieval.query_planner import Issue
from app.retrieval.source_ranking import reorder_candidates, _ranks
from app.retrieval.evidence_ranking import shortlist
from app.retrieval.evidence_packing import packed_cost
from evaluation import compare_evidence, compare_evidence_budgets as budgets
from evaluation import compare_evidence_ranking as ranking
from evaluation.result_format import digest, details_path, write_json
from test_controlled_end_to_end import frozen_case
from test_sparql_traversal import settings


def issue(query="special eligibility"):
    return Issue(issue=query,semantic_query=query,lexical_query=query,legal_intent="",
                 provided_facts=[],constraints=[],required_evidence=[])


def candidate(eid, source, score, *, seeds=("a",), text="ordinary provision", issue_ids=("I1",), priority=False):
    ev=EvidenceUnit(eid,source,text,0,0,len(text),"loc","context",())
    return Candidate(ev, paths=[Path(seed,source,score,visited=(seed,source)) for seed in seeds],
                     issue_ids=set(issue_ids),per_issue_scores={i:score for i in issue_ids},
                     score=score,priority=priority)


def cfg(method,**kw):
    return settings(evidence_policy="compact",evidence_ordering=method,**kw)


def ids(cs):
    return [c.evidence.id for c in cs]


def test_original_order_and_equal_score_ties():
    c=[candidate("a","urn:b",.8), candidate("b","urn:a",.9)]
    assert reorder_candidates(c,{},cfg("original"))==c
    assert _ranks({"a":2,"b":2,"c":1})=={"a":1,"b":1,"c":3}
    assert _ranks({"b":2,"a":2,"c":1})=={"a":1,"b":1,"c":3}


def test_graph_source_order_uses_distinct_seeds_not_duplicate_windows(monkeypatch):
    repeated=[candidate(f"w{i}","urn:repeat",.9) for i in range(5)]
    other=candidate("other","urn:corroborated",.85,seeds=("a","b"))
    weak=candidate("weak","urn:weak",.2)
    candidates=[*repeated,other,weak]
    audit={}
    def forbidden(*args,**kw):raise AssertionError("Graph-only touched text scorer")
    monkeypatch.setattr("app.retrieval.source_ranking.bm25_scores",forbidden)
    out=reorder_candidates(candidates,{"I1":issue()},cfg("source_graph"),audit)
    rows={x["source_uri"]:x for x in audit["issues"]["I1"]["source_order"]}
    assert rows["urn:repeat"]["distinct_seed_count"]==1
    assert rows["urn:repeat"]["seed_support"]==.9
    assert rows["urn:corroborated"]["seed_support"]==1.7
    assert set(ids(out))==set(ids(candidates)) and len(out)==len(candidates)
    assert ids(out).index("other") < ids(out).index("w4")
    assert "w4" in ids(out)
    assert all(any(c is original for original in candidates) for c in out)
    assert ids(candidates)==["w0","w1","w2","w3","w4","other","weak"]


def test_local_bm25_promotes_only_reached_relevant_source():
    cs=[candidate("a","urn:a",.99,text="ordinary provision"),
        candidate("b","urn:b",.8,text="unrelated provision"),
        candidate("target","urn:c",.3,text="special eligibility special eligibility")]
    issues={"I1":issue()}
    pure=reorder_candidates(cs,issues,cfg("source_graph"))
    hybrid=reorder_candidates(cs,issues,cfg("source_hybrid"))
    assert ids(pure)[0]=="a"
    assert ids(hybrid)[0]=="target"
    assert set(ids(hybrid))==set(ids(cs))
    limited,used=shortlist(hybrid,cfg("source_hybrid",evidence_candidates=1),issues)
    assert ids([c for _,c,_ in limited])==["target"]
    assert used==packed_cost([p for _,_,p in limited],cfg("source_hybrid"))
    # No lexical overlap => hybrid is exactly graph ordering.
    assert ids(reorder_candidates(cs,{"I1":issue("nonexistenttoken")},cfg("source_hybrid")))==ids(pure)


def test_multiple_issues_and_legal_dependency_preserved():
    cs=[candidate("a","urn:a",.9),candidate("dep","urn:dep",.1,priority=True),
        candidate("b","urn:b",.8,issue_ids=("I2",)),candidate("both","urn:both",.3,issue_ids=("I1","I2"))]
    out=reorder_candidates(cs,{"I1":issue(),"I2":issue("other")},cfg("source_graph"))
    assert ids(out)[:3]==["a","b","dep"]
    assert set(ids(out))==set(ids(cs))


def test_strict_configuration_and_invalid_candidate():
    with pytest.raises(ValueError,match="Source ordering requires"):
        Settings(evidence_ordering="source_hybrid",evidence_policy="compact",evidence_ranking_mode="hybrid")
    with pytest.raises(ValueError,match="Source ordering requires"):
        Settings(evidence_ordering="source_graph",evidence_policy="legacy",evidence_ranking_mode="graph_only")
    with pytest.raises(ValueError,match="Strict graph-only"):
        Settings(evidence_ordering="source_hybrid",evidence_policy="compact",evidence_ranking_mode="graph_only",paired_semantic_ablation=True)
    c=candidate("x","urn:a",.5)
    with pytest.raises(ValueError,match="Duplicate"):
        reorder_candidates([c,c],{"I1":issue()},cfg("source_graph"))


def test_real_frozen_pool_and_gold_isolation(frozen_case,monkeypatch):
    g,store,s,bench,rubric,replay=frozen_case
    compact,raw=compare_evidence.load_comparison(replay)
    q=json.loads(bench.read_bytes())["questions"][0]
    frozen=raw["rows"][0]
    ref=budgets.run_one(q,frozen,store,s,[s.evidence_context_budget],[s.evidence_candidates])[0]
    def forbidden(*args,**kw):raise AssertionError("Fresh graph retrieval or model call")
    monkeypatch.setattr(g,"query",forbidden)
    for name in ("plan_question","link_concepts","graph_search","expand_dependencies","discover_evidence","rank_and_merge"):
        monkeypatch.setattr("app.pipeline."+name,forbidden)
    result,audit=ranking.run_one(q,frozen,store,s,ref)
    assert result["baseline_verified_against_budget_reference"]
    assert all(m["candidate_provenance_valid"] for m in result["methods"].values())
    other,audit2=ranking.run_one({**q,"required_source_groups":[["urn:other"]]},frozen,store,s)
    assert audit["methods"]==audit2["methods"],"Gold affected rankings or shortlist"
    assert set(audit["methods"]["source_hybrid"]["ranked_evidence_ids"])==set(audit["methods"]["original"]["ranked_evidence_ids"])
    bad=json.loads(json.dumps(ref));key=budgets.arm_name(s.evidence_context_budget,s.evidence_candidates)
    bad["arms"][key]["shortlisted_evidence_ids"]=["invented"]
    with pytest.raises(ValueError,match="evidence IDs"):
        ranking.run_one(q,frozen,store,s,bad)


def test_ranking_cli_reference_and_no_overwrite(tmp_path,monkeypatch,frozen_case):
    g,store,s,bench,rubric,replay=frozen_case
    compact,raw=compare_evidence.load_comparison(replay)
    qs=json.loads(bench.read_bytes())["questions"]
    b,k=s.evidence_context_budget,s.evidence_candidates
    rows=[budgets.run_one(q,f,store,s,[b],[k])[0] for q,f in zip(qs,raw["rows"])]
    reference=tmp_path/"budget.json";output=tmp_path/"ranking.json"
    write_json(reference,{"schema_version":budgets.SCHEMA,"execution_integrity":{"status":"complete"},
        "dataset_fingerprint":raw["dataset_fingerprint"],"index_id":raw["index_id"],
        "frozen_comparison_settings":raw["frozen_comparison_settings"],"benchmark":raw["benchmark"],
        "comparison_grid":{"baseline_arm":budgets.arm_name(b,k)},
        "replay":{"sha256":digest(replay),"audit_sha256":compact["audit"]["sha256"]},"results":rows})
    monkeypatch.setattr(ranking,"Settings",lambda **kw:s)
    monkeypatch.setattr(ranking,"prepare_graph",lambda settings:(store,{"usable":True},tmp_path))
    monkeypatch.setattr(ranking,"index_identity",lambda *args:"test-index")
    def forbidden(*args,**kw):raise AssertionError("Fresh SPARQL")
    monkeypatch.setattr(g,"query",forbidden)
    monkeypatch.setattr(sys,"argv",["evaluation.compare_evidence_ranking","--benchmark",str(bench),
        "--replay",str(replay),"--reference",str(reference),"--output",str(output)])
    ranking.main()
    result=json.loads(output.read_bytes())
    assert result["summary"]["complete_matched_questions"]==2
    assert all(r["baseline_verified_against_budget_reference"] for r in result["results"])
    assert result["methods"]["source_hybrid"]["uses_source_text"] is True
    assert result["methods"]["source_graph"]["uses_source_text"] is False
    assert result["audit"]["sha256"]==digest(details_path(output))
    with pytest.raises(SystemExit):ranking.main()


def test_controlled_end_to_end_ordering_pair(tmp_path,monkeypatch,frozen_case):
    from evaluation import compare_end_to_end as e2e
    from test_controlled_end_to_end import configure
    llm,judge,out=configure(tmp_path,monkeypatch,frozen_case)
    sys.argv.extend(["--baseline-policy","compact","--challenger-policy","compact",
                     "--baseline-ordering","original","--challenger-ordering","source_hybrid"])
    e2e.main()
    report=json.loads(out.read_bytes())
    assert report["summary"]["complete_judged_pairs"]==2
    assert report["mode"]=="graph_constrained_comparison"
    assert report["arm_ordering"]["compact_source_hybrid"]["uses_source_text"]
    assert report["results"][0]["execution_order"]==["compact_original","compact_source_hybrid"]
    assert len(judge.calls)==4


def test_production_ordering_integrates_with_actual_graph(tmp_path):
    from app.pipeline import LegalGraphRAG
    from app.indexing.vector_store import MemoryConceptIndex, make_vectors
    from app.knowledge_graph.graph_builder import GraphStore
    from test_pipeline import toy,HashEmbedder,MockLLM
    g,p,u=toy(tmp_path)
    for method in ("source_graph","source_hybrid"):
        s=cfg(method,traversal_backend="sparql")
        st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
        model=LegalGraphRAG(s,st,MemoryConceptIndex(st,vec),vec,em,MockLLM())
        result=model.ask("Can qualified applicants receive a grant?",True)
        meta=result["retrieval"]
        assert meta["evidence_ordering"]["method"]==method
        assert meta["source_text_similarity_used"]==(method=="source_hybrid")
        assert meta["traversal_backend"]=="sparql"
        assert meta["candidate_pool"]
