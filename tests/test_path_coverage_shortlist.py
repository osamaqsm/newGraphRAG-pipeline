"""Offline, ontology-agnostic tests of rank-preserving graph-path selection."""
from dataclasses import replace
import json
import pytest
from app.knowledge_graph.models import Candidate, Path, Step
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import MemoryConceptIndex, make_vectors
from app.retrieval.evidence_ranking import shortlist, evidence_payload
from app.retrieval.evidence_packing import packed_cost
from app.retrieval.path_coverage_shortlist import GraphCoverageObjective, shortlist_diagnostics
from app.retrieval.query_planner import Plan
from app.pipeline import LegalGraphRAG
from evaluation import compare_evidence, compare_traversal
from test_pipeline import toy, HashEmbedder, MockLLM
from test_sparql_traversal import settings
from test_controlled_end_to_end import frozen_case, configure


def candidates_for_test(tmp_path):
    g,p,u=toy(tmp_path)
    st=GraphStore(g,p,settings())
    ev=next(iter(st.evidence.values()))
    def make(n,source,issue,score,seed,branch,dependency=False,metadata=()):
        src="urn:src:"+source;sd="urn:seed:"+seed
        ev2=replace(ev,id=f"test-{n}",source_uri=src,source_metadata=metadata)
        step=Step(branch,sd,"urn:predicate",src,"forward","evidence_link",1.)
        return Candidate(ev2,[Path(sd,src,score,(step,),(sd,src),dependency)],
                         {issue},{issue:score},score,dependency)
    # The compact prefix overrepresents one source/branch, despite a strong
    # reached alternative. Scores and rank order are fixed, no gold in policy.
    return [
        make(0,"a","I1",1.,"s1","edge1"),
        make(1,"a","I1",.97,"s1","edge1"),
        make(2,"a","I1",.96,"s1","edge1"),
        make(3,"b","I2",.95,"s2","edge2",True),
        make(4,"c","I1",.9,"s3","edge3"),
        make(5,"d","I2",.88,"s4","edge4")]


def test_improves_surrogate_protects_anchors_and_original_order(tmp_path):
    cs=candidates_for_test(tmp_path)
    s=settings(evidence_policy="path_coverage",evidence_candidates=4,evidence_context_budget=12000)
    old,old_cost=shortlist(cs,s.model_copy(update={"evidence_policy":"compact"}))
    new,new_cost=shortlist(cs,s)
    repeat,cost=shortlist(cs,s)
    diag=shortlist_diagnostics(cs,old,new,s)
    assert diag["protected_retained"]
    assert diag["improved_objective"]>diag["baseline_objective"]
    assert diag["added_evidence_ids"] and diag["removed_evidence_ids"]
    assert {c.evidence.source_uri for _,c,_ in new}=={"urn:src:a","urn:src:b","urn:src:c","urn:src:d"}
    assert [c.evidence.id for _,c,_ in new]==["test-0","test-3","test-4","test-5"]
    assert all(c is cs[int(c.evidence.id.split("-")[-1])] for _,c,_ in new)
    assert new==repeat and new_cost==cost
    assert new_cost==packed_cost([p for _,_,p in new],s)<=s.evidence_context_budget
    assert len(new)<=s.evidence_candidates
    assert [p["evidence_id"] for _,_,p in new]==["E1","E2","E3","E4"]


def test_incremental_score_matches_complete_score(tmp_path):
    cs=candidates_for_test(tmp_path);obj=GraphCoverageObjective(cs,4)
    for selected in (set(),{0},{0,3},{1,2,4}):
        state=obj.state(selected)
        for j in set(range(len(cs)))-selected:
            assert obj.value_after(state,j)==pytest.approx(obj.state(selected|{j}).score,abs=1e-12)


def test_budget_uses_real_packed_fragments_and_never_changes_text(tmp_path):
    cs=candidates_for_test(tmp_path)
    for j,c in enumerate(cs):
        c.evidence=replace(c.evidence,text=("evidence "+str(j)+" ")*(20+110*j),
                           source_metadata=tuple(("shared metadata",f"value {n}") for n in range(160)))
    s=settings(evidence_policy="path_coverage",evidence_candidates=5,evidence_context_budget=2000)
    baseline,used=shortlist(cs,s.model_copy(update={"evidence_policy":"compact"}))
    out,cost=shortlist(cs,s)
    assert cost==packed_cost([p for _,_,p in out],s)<=s.evidence_context_budget
    assert len(out)<=s.evidence_candidates
    diag=shortlist_diagnostics(cs,baseline,out,s)
    assert diag["improved_objective"]>=diag["baseline_objective"]-1e-12
    assert diag["protected_retained"]
    for alias,c,p in out:
        assert p==evidence_payload(c,alias)
    assert shortlist([],s)==([],0)
    with pytest.raises(ValueError,match="graph_only"):
        shortlist(cs,s.model_copy(update={"evidence_ranking_mode":"hybrid"}))


def test_new_policy_only_uses_frozen_graph_reached_candidates(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path);s=settings(traversal_backend="sparql",evidence_policy="path_coverage")
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    model=LegalGraphRAG(s,st,MemoryConceptIndex(st,vec),vec,em,MockLLM())
    question="Can qualified applicants receive a grant?"
    r=model.ask(question,True)
    assert r["retrieval"]["evidence_policy"]=="path_coverage"
    from evaluation.provenance import validate_paths
    assert all(v is True for v in validate_paths(st,r).values())
    plan=Plan.model_validate(r["retrieval"]["plan"])
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    seeds={i:list(r["retrieval"]["diagnostics"]["issues"][i]["seed_scores"].items()) for i in issues}
    vectors=dict(zip(issues,em.embed([compare_traversal.issue_text(i) for i in issues.values()])))
    inputs={"plan":plan.model_dump(),"seeds":seeds,"query_vectors":vectors}
    trace=compare_traversal.run_method("C_adaptive_sparql",st,vec,s,issues,seeds,vectors)
    archive={"id":"Q1",**inputs,"frozen_input_sha256":compare_traversal.sha(inputs),
             "methods":{"C_adaptive_sparql":trace}}
    def forbidden(*a,**kw):raise AssertionError("New traversal or text similarity requested")
    monkeypatch.setattr(g,"query",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    q={"id":"Q1","question":question,"required_source_groups":[[u("p1")]],"category":"direct"}
    methods=(*compare_evidence.POLICIES,"path_coverage")
    row,audit=compare_evidence.run_one(q,archive,st,s,methods)
    assert row["methods"]["path_coverage"]["candidate_provenance_valid"] is True
    assert row["ranked_pool_sha256"]==trace["ranked_digest"]
    assert row["methods"]["path_coverage"]["changes_vs_compact"]["protected_retained"]
    summary=compare_evidence.summarize([row],1,methods)
    assert summary["complete_pairs"]==1
    assert summary["path_coverage_vs_compact"]["questions_unchanged"]==1
    # Gold cannot influence the selected IDs or the packed evidence.
    q2={**q,"required_source_groups":[[u("p3")]]}
    _,other=compare_evidence.run_one(q2,archive,st,s,methods)
    assert audit["methods"]["path_coverage"]==other["methods"]["path_coverage"]


def test_controlled_comparison_can_compare_compact_and_path_coverage(tmp_path,monkeypatch,frozen_case):
    from evaluation import compare_end_to_end as e2e
    llm,judge,out=configure(tmp_path,monkeypatch,frozen_case)
    import sys
    sys.argv.extend(["--baseline-policy","compact","--challenger-policy","path_coverage"])
    e2e.main()
    report=json.loads(out.read_bytes())
    assert set(report["methods"])=={"compact","path_coverage"}
    assert report["summary"]["complete_judged_pairs"]==2
    assert report["summary"]["path_coverage_minus_compact"]["end_to_end_success_rate"]==0
    assert report["results"][0]["execution_order"]==["compact","path_coverage"]
    assert len(judge.calls)==4

def test_offline_cli_opt_in_preserves_previous_methods(tmp_path,monkeypatch,frozen_case):
    _,st,s,bench,rubric,replay=frozen_case
    from evaluation.result_format import digest,details_path
    import sys
    out=tmp_path/"shortlists.json"
    monkeypatch.setattr(compare_evidence,"Settings",lambda **kw:s)
    monkeypatch.setattr(compare_evidence,"prepare_graph",lambda settings:(st,{"usable":True},tmp_path))
    monkeypatch.setattr(compare_evidence,"index_identity",lambda *args:"test-index")
    monkeypatch.setattr(sys,"argv",["evaluation.compare_evidence","--benchmark",str(bench),
        "--replay",str(replay),"--output",str(out),"--include-path-coverage"])
    compare_evidence.main()
    report=json.loads(out.read_bytes())
    assert report["summary"]["complete_pairs"]==2
    assert report["summary"]["path_coverage_vs_compact"]["protected_retained_all"]
    assert set(report["methods"])=={"legacy","compact","coverage","path_coverage"}
    assert report["audit"]["sha256"]==digest(details_path(out))


def test_graph_branch_distinguishes_downstream_dependencies(tmp_path):
    a,b=candidates_for_test(tmp_path)[:2]
    p=a.paths[0]
    one=Step("dependency-A",p.node_uri,"urn:relation","urn:other:a","forward","legal_dependency",1.)
    two=replace(one,edge_id="dependency-B",object="urn:other:b")
    a.paths=[replace(p,steps=(*p.steps,one))]
    b.paths=[replace(p,steps=(*p.steps,two))]
    objective=GraphCoverageObjective([a,b],2)
    assert (p.seed_uri,one.edge_id,one.direction) in objective.branches[0]
    assert (p.seed_uri,two.edge_id,two.direction) in objective.branches[1]
    assert objective.branches[0]!=objective.branches[1]
    # Long paths distribute rather than multiply their path mass.
    assert sum(objective.branches[0].values())==pytest.approx(1.)
