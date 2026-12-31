"""Budget-grid replay, exact admission audit, and gold isolation (offline)."""
from dataclasses import replace
import json
import sys
import pytest

from app.knowledge_graph.models import Candidate, EvidenceUnit
from app.retrieval.evidence_ranking import shortlist
from app.retrieval.evidence_packing import packed_cost
from evaluation import compare_evidence, compare_evidence_budgets as budgets
from evaluation.result_format import digest, details_path, write_json
from test_controlled_end_to_end import frozen_case
from test_sparql_traversal import settings


def fake_candidates():
    return [Candidate(EvidenceUnit(str(i),f"urn:source:{i}","Source text. "*(15+20*i),
                    0,0,100,"locator","context",())) for i in range(6)]


def test_budget_grid_and_exact_prefix_of_larger_cap():
    s=settings(evidence_policy="compact")
    assert budgets.design(12000,20)==([12000,16000,20000],[20,30])
    assert budgets.design(12000,20,[12000,14000],[20])==([12000,14000],[20])
    cs=fake_candidates()
    for b in (1000,1800):
        big,used=shortlist(cs,budgets.config(s,b,5))
        for k in (1,2,5):
            config=budgets.config(s,b,k)
            direct,cost=shortlist(cs,config)
            assert direct==big[:k]
            assert cost==packed_cost([p for _,_,p in big[:k]],config)
    with pytest.raises(ValueError):
        budgets.design(12000,20,[0],[20])


def test_missing_group_classifies_actual_skipped_and_unvisited():
    cs=fake_candidates()
    # Compact scanned ranks 1 through 3, accepting ranks 1 and 3.
    limited=[("E1",cs[0],{}),("E2",cs[2],{})]
    groups=[["urn:source:0"],["urn:source:1"],["urn:source:5"],
            ["urn:source:1","urn:source:5"],["urn:absent"]]
    g,admission=budgets.group_diagnostics(groups,cs,limited,2)
    assert [x["status"] for x in g]==[
        "covered","token_budget_skip","candidate_cap_stop","mixed_token_and_cap","not_reached"]
    assert g[1]["first_ranked_evidence_position"]==2
    assert g[2]["matching_candidates_after_cap"]==1
    assert admission=={"cap_reached":True,"ranked_candidates_examined":3,
                       "token_skipped_candidates":1,"candidates_after_cap":3}
    # If cap did not bind, every unselected candidate was examined.
    g,admission=budgets.group_diagnostics(groups,cs,limited,3)
    assert g[2]["status"]=="token_budget_skip"
    assert admission["token_skipped_candidates"]==4


def test_gold_witness_is_feasible_not_a_retrieval_arm():
    cs=fake_candidates()
    s=settings(evidence_policy="compact",evidence_context_budget=12000,evidence_candidates=2)
    base,_=shortlist(cs,s)
    groups=[["urn:source:2"],["urn:source:4"],["urn:absent"]]
    witness=budgets.gold_fit_witness(groups,cs,s,base)
    assert witness["attempted"] and witness["gold_assisted_diagnostic_only"]
    assert witness["all_reached_groups_fit"]
    assert witness["covered_groups"]==[1,2] and witness["packed_tokens"]<=12000
    assert witness["evidence_count"]<=2
    # It did not change the production shortlist.
    assert [c.evidence.id for _,c,_ in shortlist(cs,s)[0]]==["0","1"]
    s=s.model_copy(update={"evidence_candidates":1})
    assert not budgets.gold_fit_witness(groups,cs,s,shortlist(cs,s)[0])["all_reached_groups_fit"]


def test_baseline_verification_checks_actual_source_set():
    q={"id":"q","question":"question"}
    frozen={"frozen_input_sha256":"input"};trace={"ranked_digest":"pool"}
    metric={"recall":1.,"precision":1.,"mrr":1.,"coverage":True}
    current={"shortlist_tokens":100,"shortlist_evidence_count":1,"shortlist_source_count":1,
             "shortlisted_sources":["a"],"missing_shortlist_groups":[],
             "reached":metric,"candidate_at_5":metric,"shortlist":metric}
    old={"question":"question","frozen_input_sha256":"input","ranked_pool_sha256":"pool",
         "methods":{"compact":current}}
    budgets.verify_previous(q,current,old,frozen,trace)
    with pytest.raises(ValueError,match="shortlisted_sources"):
        budgets.verify_previous(q,{**current,"shortlisted_sources":["b"]},old,frozen,trace)


def test_actual_archived_pool_replay_no_new_retrieval_and_no_gold_leak(tmp_path,monkeypatch,frozen_case):
    g,store,s,bench,rubric,replay=frozen_case
    compact,raw=compare_evidence.load_comparison(replay)
    q=json.loads(bench.read_bytes())["questions"][0]
    row=raw["rows"][0]
    prev,_=compare_evidence.run_one(q,row,store,s)
    def forbidden(*a,**k):raise AssertionError("New retrieval/model/score call")
    monkeypatch.setattr(g,"query",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    monkeypatch.setattr("app.pipeline.plan_question",forbidden)
    monkeypatch.setattr("app.pipeline.link_concepts",forbidden)
    bs,ks=budgets.design(s.evidence_context_budget,s.evidence_candidates)
    result,audit=budgets.run_one(q,row,store,s,bs,ks,prev)
    assert result["baseline_verified_against_previous"]
    assert len(result["arms"])==6
    assert result["ranked_pool_sha256"]==row["methods"]["C_adaptive_sparql"]["ranked_digest"]
    assert all(x["candidate_provenance_valid"] for x in result["arms"].values())
    q2={**q,"required_source_groups":[["urn:decoy"]]}
    changed,audit2=budgets.run_one(q2,row,store,s,bs,ks)
    assert audit["arms"]==audit2["arms"],"Gold affected the selected IDs or packed content"
    summary=budgets.summarize([result],1,bs,ks,s.evidence_context_budget,s.evidence_candidates)
    assert summary["complete_matched_questions"]==1
    assert summary["reached"]["recall"]==1


def test_cli_full_grid_and_verified_reference(tmp_path,monkeypatch,frozen_case):
    g,store,s,bench,rubric,replay=frozen_case
    compact,raw=compare_evidence.load_comparison(replay)
    qs=json.loads(bench.read_bytes())["questions"]
    rows=[compare_evidence.run_one(q,r,store,s)[0] for q,r in zip(qs,raw["rows"])]
    previous=tmp_path/"previous_evidence.json";output=tmp_path/"budgets.json"
    write_json(previous,{"schema_version":"legal-graphrag-evidence-comparison.v1",
        "execution_integrity":{"status":"complete"},"dataset_fingerprint":raw["dataset_fingerprint"],
        "index_id":raw["index_id"],"frozen_comparison_settings":raw["frozen_comparison_settings"],
        "benchmark":raw["benchmark"],"replay":{"sha256":digest(replay),"audit_sha256":compact["audit"]["sha256"]},
        "results":rows})
    monkeypatch.setattr(budgets,"Settings",lambda **kw:s)
    monkeypatch.setattr(budgets,"prepare_graph",lambda settings:(store,{"usable":True},tmp_path))
    monkeypatch.setattr(budgets,"index_identity",lambda *args:"test-index")
    def forbidden(*a,**k):raise AssertionError("SPARQL called during replay")
    monkeypatch.setattr(g,"query",forbidden)
    monkeypatch.setattr(sys,"argv",["evaluation.compare_evidence_budgets","--benchmark",str(bench),
                    "--replay",str(replay),"--reference",str(previous),"--output",str(output)])
    budgets.main()
    out=json.loads(output.read_bytes())
    assert out["summary"]["complete_matched_questions"]==2
    assert all(r["baseline_verified_against_previous"] for r in out["results"])
    assert len(out["summary"]["arms"])==6
    assert out["audit"]["sha256"]==digest(details_path(output))
    with pytest.raises(SystemExit):
        budgets.main()


def test_controlled_downstream_budget_pair_same_policy(tmp_path,monkeypatch,frozen_case):
    from evaluation import compare_end_to_end as e2e
    from test_controlled_end_to_end import configure
    llm,judge,out=configure(tmp_path,monkeypatch,frozen_case)
    sys.argv.extend(["--baseline-policy","compact","--challenger-policy","compact",
                      "--baseline-budget","12000","--challenger-budget","16000"])
    e2e.main()
    report=json.loads(out.read_bytes())
    assert report["summary"]["complete_judged_pairs"]==2
    assert report["arm_settings"]["compact_b12000_k20"]["evidence_context_budget"]==12000
    assert report["arm_settings"]["compact_b16000_k20"]["evidence_context_budget"]==16000
    assert report["frozen_comparison_settings"]["evidence_context_budget"]==12000
    assert report["results"][0]["execution_order"]==["compact_b12000_k20","compact_b16000_k20"]
    assert len(judge.calls)==4
