"""Offline paired replay integration: real SPARQL archive, mocked model calls."""
import json
import sys
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.indexing.vector_store import MemoryConceptIndex, make_vectors
from app.knowledge_graph.graph_builder import GraphStore
from app.pipeline import LegalGraphRAG
from app.retrieval.query_planner import Plan
from evaluation import compare_end_to_end as e2e, compare_traversal
from evaluation.result_format import details_path, digest, write_json
from test_pipeline import HashEmbedder, MockLLM, toy
from test_sparql_traversal import settings


class Judge:
    def __init__(self):
        self.calls = []
    def generate_structured(self, **kw):
        self.calls.append(kw)
        assert kw["schema_name"] == "simple_legal_generation_evaluation_v1"
        assert kw["payload"]["reference_answer"] == "GOLD ONLY"
        assert kw["payload"]["verified_cited_evidence"]
        return SimpleNamespace(data={
            "correctness_grade":2, "faithfulness_grade":2,
            "missing_required_facts":[], "incorrect_required_facts":[],
            "correct_abstention":None, "reason_ar":"ok"},
            usage=SimpleNamespace(to_dict=lambda: {"input_tokens":1,"output_tokens":1}))
    def close(self): pass


class NoGoldLLM(MockLLM):
    def generate_structured(self, **kw):
        assert "GOLD ONLY" not in json.dumps(kw["payload"])
        assert kw["schema_name"] != "adaptive_legal_query"
        return super().generate_structured(**kw)


@pytest.fixture
def frozen_case(tmp_path):
    g,p,u=toy(tmp_path)
    s=settings(traversal_backend="sparql")
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    question="Can qualified applicants receive a grant?"
    r=LegalGraphRAG(s,st,MemoryConceptIndex(st,vec),vec,em,MockLLM()).ask(question,True)
    plan=Plan.model_validate(r["retrieval"]["plan"])
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    seeds={i:list(r["retrieval"]["diagnostics"]["issues"][i]["seed_scores"].items()) for i in issues}
    vectors=dict(zip(issues,em.embed([compare_traversal.issue_text(i) for i in issues.values()])))
    inputs={"plan":plan.model_dump(),"seeds":seeds,"query_vectors":vectors}
    trace=compare_traversal.run_method("C_adaptive_sparql",st,vec,s,issues,seeds,vectors)
    key=compare_traversal.sha(inputs)
    bench=tmp_path/"bench.json";replay=tmp_path/"previous.json";side=details_path(replay)
    rubric=tmp_path/"rubric.json"
    qs=[{"id":f"Q{i}","question":question,"category":"direct","required_source_groups":[[u("p1")]],
         "expected_status":"answerable"} for i in (1,2)]
    write_json(bench,{"questions":qs})
    write_json(rubric,{"benchmark_sha256":digest(bench),"source_sha256":"test","post_hoc":False,
                       "questions":[{"id":q["id"],"question":question,"expected_status":"answerable",
                         "reference_answer":"GOLD ONLY","criteria":[{"id":"f1","criterion":"Grant eligibility"}],
                         "reference_passages":[{"id":"p1","text":"Qualified applicants may receive a grant."}]}
                         for q in qs]})
    m={"schema_version":"legal-graphrag-retrieval-comparison.v1","mode":"graph_only",
       "dataset_fingerprint":st.profile.fingerprint,"index_id":"test-index",
       "embedding_model":s.openai_embedding_model,"benchmark":{"sha256":digest(bench)},
       "frozen_comparison_settings":{k:getattr(s,k) for k in compare_traversal.CONFIG_KEYS}}
    write_json(side,{**m,"rows":[{"id":q["id"],**inputs,"frozen_input_sha256":key,
                                "methods":{"C_adaptive_sparql":trace}} for q in qs]})
    write_json(replay,{**m,"execution_integrity":{"status":"complete"},
                       "audit":{"details_file":side.name,"sha256":digest(side)},
                       "results":[{"id":q["id"],"question":question,"frozen_input_sha256":key} for q in qs]})
    return g,st,s,bench,rubric,replay


def configure(tmp_path,monkeypatch,frozen_case):
    g,st,s,bench,rubric,replay=frozen_case
    llm=NoGoldLLM();judge=Judge();out=tmp_path/"paired.json"
    monkeypatch.setattr(e2e,"Settings",lambda **kw:s)
    monkeypatch.setattr(e2e,"prepare_graph",lambda settings:(st,{"usable":True},tmp_path))
    monkeypatch.setattr(e2e,"index_identity",lambda *args:"test-index")
    monkeypatch.setattr(e2e,"build_pipeline_llm",lambda *args:llm)
    monkeypatch.setattr(e2e,"ReferenceProvider",lambda *args:judge)
    def forbidden(*a,**k):raise AssertionError("New retrieval attempted")
    monkeypatch.setattr(g,"query",forbidden)
    for name in ("plan_question","link_concepts","graph_search","expand_dependencies","discover_evidence","rank_and_merge"):
        monkeypatch.setattr("app.pipeline."+name,forbidden)
    monkeypatch.setattr("app.pipeline.LegalGraphRAG.from_settings",forbidden)
    monkeypatch.setattr(sys,"argv",["evaluation.compare_end_to_end","--benchmark",str(bench),
        "--reference-rubric",str(rubric),"--replay",str(replay),"--output",str(out),"--judge-model","test-judge"])
    return llm,judge,out


def test_cli_pair_same_pool_no_retrieval_and_no_gold(tmp_path,monkeypatch,frozen_case):
    llm,judge,out=configure(tmp_path,monkeypatch,frozen_case)
    e2e.main()
    report=json.loads(out.read_bytes())
    assert report["summary"]["complete_judged_pairs"]==2
    assert report["summary"]["paired_outcomes"]["both_correct"]==2
    assert report["summary"]["compact_minus_legacy"]["end_to_end_success_rate"]==0
    assert report["results"][0]["execution_order"]==["legacy","compact"]
    assert report["results"][1]["execution_order"]==["compact","legacy"]
    assert len(judge.calls)==4 and llm.stages.count("grounded_legal_claims")==4
    assert report["audit"]["sha256"]==digest(details_path(out))
    raw=json.loads(details_path(out).read_bytes())
    for pair in raw["rows"]:
        for p in e2e.POLICIES:
            r=pair["methods"][p];diag=r["result"]["retrieval"]["diagnostics"]
            assert diag["ranked_pool_sha256"]==pair["ranked_pool_sha256"]
            assert diag["embedding_input_tokens"]==0
            assert r["graph_provenance_valid"] is True
            assert r["shortlist"]["recall"]==1
    with pytest.raises(SystemExit):
        e2e.main() # does not overwrite existing results


def test_preflight_corrupt_archive_no_paid_calls(tmp_path,monkeypatch,frozen_case):
    llm,judge,out=configure(tmp_path,monkeypatch,frozen_case)
    side=details_path(frozen_case[-1]);side.write_text("{}",encoding="utf8")
    with pytest.raises(ValueError,match="checksum"):
        e2e.main()
    assert not llm.stages and not judge.calls and not out.exists()


def test_pair_exclusion_does_not_count_missing_as_success():
    incomplete={"id":"q","methods":{"legacy":{"id":"q","error":"failure"}}}
    summary=e2e.summarize([incomplete],1)
    assert summary["complete_judged_pairs"]==0
    assert summary["excluded_or_failed_pairs"]==1
    assert summary["compact_minus_legacy"]["end_to_end_success_rate"] is None
    assert summary["all_processed_method_metrics"]["legacy"]["end_to_end_success_rate"]==0
