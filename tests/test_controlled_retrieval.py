"""Frozen A/B/C and compact reports; no external calls."""
import json
import sys
from types import SimpleNamespace
import pytest
from test_pipeline import toy, HashEmbedder, MockLLM
from test_sparql_traversal import settings
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import make_vectors, MemoryConceptIndex
from app.pipeline import LegalGraphRAG
from evaluation import run, compare_traversal as compare, result_format as fmt


def fixture(tmp_path):
    g,p,u=toy(tmp_path)
    s=settings(traversal_backend="python")
    store=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(store,em)
    question={"id":"Q1","category":"direct","question":"Can qualified applicants receive a grant?",
              "expected_status":"answerable","reference_answer":"A grant is available.",
              "required_source_groups":[[u("p1")]]}
    return store,s,em,vec,question


def test_readable_default_keeps_complete_full_archive(tmp_path,monkeypatch):
    store,s,em,vec,q=fixture(tmp_path)
    monkeypatch.setattr(run.LegalGraphRAG,"from_settings",staticmethod(
        lambda config:LegalGraphRAG(config,store,MemoryConceptIndex(store,vec),vec,em,MockLLM())))
    bench=tmp_path/"benchmark.json";out=tmp_path/"result.json"
    b={"name":"Sample","version":"1","questions":[q]}
    fmt.write_json(bench,b)
    monkeypatch.setattr(sys,"argv",["evaluation.run","--benchmark",str(bench),"--output",str(out),
                                   "--mode","graph_only","--traversal","python"])
    run.main()
    compact=json.loads(out.read_bytes());raw=fmt.load_archive(out)
    assert compact["schema_version"]==fmt.SCHEMA
    assert compact["benchmark"]["name"]=="Sample"
    assert compact["summary"]["questions_completed"]==1
    assert compact["summary"]["retrieval"]["selected"]["recall"]==raw["summary"]["selected_recall"]
    assert compact["results"][0]["reference_answer"]==q["reference_answer"]
    assert compact["results"][0]["answer"]==raw["rows"][0]["result"]["answer"]
    assert "candidate_pool" not in compact["results"][0]["retrieval"]
    assert raw["rows"][0]["result"]["retrieval"]["candidate_pool"]
    assert compact["audit"]["sha256"]==fmt.digest(fmt.details_path(out))
    assert compact["execution_integrity"]["checkpoint_resume_enabled"] is False
    fmt.details_path(out).write_text("{}",encoding="utf8")
    with pytest.raises(ValueError,match="checksum"):fmt.load_archive(out)


def test_controlled_replay_only_one_shared_embedding_and_exact_parity(tmp_path,monkeypatch):
    store,s,em,vec,q=fixture(tmp_path)
    model=LegalGraphRAG(s,store,MemoryConceptIndex(store,vec),vec,em,MockLLM())
    archived=model.ask(q["question"],True)
    row={"id":q["id"],"question":q["question"],"result":archived}
    class Once:
        def __init__(self):self.calls=0
        def embed(self,texts):self.calls+=1;return em.embed(texts)
    embed=Once()
    seen=[]
    orig=compare.run_method
    def observe(name,*args):
        seen.append((name,id(args[-1]),id(args[-2])))
        return orig(name,*args)
    monkeypatch.setattr(compare,"run_method",observe)
    def forbidden(*a,**k):raise AssertionError("Global evidence similarity called")
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    r,audit=compare.compare_question(q,row,store,vec,s,embed)
    assert embed.calls==1
    assert len(seen)==3 and len({x[1:] for x in seen})==1
    assert r["A_B_parity"]=={"ranked_candidates_scores_paths_identical":True,"shortlist_identical":True}
    assert all(m["candidate_provenance_valid"] for m in r["methods"].values())
    assert all(m["shortlist"]["recall"]==1 for m in r["methods"].values())
    assert r["frozen_input_sha256"]==audit["frozen_input_sha256"]
    assert compare.summarize([r],1)["complete_pairs"]==1
    assert compare.summarize([r],1)["recall_delta"]["B_minus_A"]["shortlist"]==0
    r["methods"]["B_sparql"]={"error":"query failed"}
    assert compare.summarize([r],1)["complete_pairs"]==0
    assert compare.summarize([r],1)["retrieval"]["A_python"]["shortlist"]["recall"] is None


def test_replay_validation_and_cli(tmp_path,monkeypatch):
    store,s,em,vec,q=fixture(tmp_path)
    bench=tmp_path/"benchmark.json";old=tmp_path/"old.json";out=tmp_path/"comparison.json"
    fmt.write_json(bench,{"name":"Sample","expected_kg_fingerprint":store.profile.fingerprint,"questions":[q]})
    model=LegalGraphRAG(s,store,MemoryConceptIndex(store,vec),vec,em,MockLLM())
    result=model.ask(q["question"],True)
    raw={"benchmark_sha256":fmt.digest(bench),"dataset_fingerprint":store.profile.fingerprint,
         "mode":"graph_only","evidence_ranking_mode":"graph_only","embedding_model":s.openai_embedding_model,
         "retrieval_config":{k:getattr(s,k) for k in compare.CONFIG_KEYS},
         "rows":[{"id":q["id"],"question":q["question"],"result":result}]}
    fmt.write_json(old,raw)
    compare.validate_replay(raw,fmt.digest(bench),store,s)
    with pytest.raises(ValueError,match="settings differ"):
        compare.validate_replay(raw,fmt.digest(bench),store,s.model_copy(update={"beam_width":99}))
    with pytest.raises(ValueError,match="fingerprint"):
        compare.validate_replay(raw,"wrong",store,s)
    class Embed:
        tokens=0
        def __init__(self,settings):pass
        def embed(self,texts):self.tokens+=len(texts);return em.embed(texts)
        def close(self):pass
    monkeypatch.setattr(compare,"Settings",lambda **kwargs:s)
    monkeypatch.setattr(compare,"prepare_graph",lambda settings:(store,{"usable":True},tmp_path))
    monkeypatch.setattr(compare,"index_identity",lambda *args:"cache")
    monkeypatch.setattr(compare,"load_vectors",lambda *args:vec)
    monkeypatch.setattr(compare,"OpenAIEmbedder",Embed)
    monkeypatch.setattr(sys,"argv",["evaluation.compare_traversal","--benchmark",str(bench),
                                   "--replay",str(old),"--output",str(out)])
    compare.main()
    d=json.loads(out.read_bytes())
    assert d["summary"]["complete_pairs"]==1
    assert d["replay"]["llm_judge_calls"]==0
    assert d["replay"]["concept_linking_calls"]==0
    assert d["summary"]["A_B_parity"]["identical_shortlists"]==1
    assert d["audit"]["sha256"]==fmt.digest(fmt.details_path(out))
    assert d["embedding_input_tokens"]>0
