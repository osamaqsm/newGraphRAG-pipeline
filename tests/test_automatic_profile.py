"""Offline startup lifecycle and profile-validation recovery, without API calls."""
from unittest.mock import Mock
import pytest
from app.config import Settings
from app.knowledge_graph.ontology_profiler import build_profile
from app.knowledge_graph.preparation import prepare_graph
from app.pipeline import LegalGraphRAG
from test_pipeline import HashEmbedder, MockLLM, toy


def fixture_settings(tmp_path, **kwargs):
    g, profile, uri = toy(tmp_path)
    settings = Settings(_env_file=None, kg_ttl_path=tmp_path/"graph.ttl",
        ontology_path=None, abox_path=None, profile_path=None,
        artifact_dir=tmp_path/"artifacts", index_backend="memory",
        **kwargs)
    return g, profile, uri, settings


def test_cold_start_then_warm_start_then_new_dataset(tmp_path, monkeypatch):
    from app.llm import llm_provider
    import app.pipeline as pipeline
    g,p,u,s=fixture_settings(tmp_path)
    profile_calls=[]
    embeds=[]
    class Model(MockLLM):
        def generate_structured(self, **kwargs):
            if kwargs["schema_name"]=="legal_ontology_profile_batch":
                profile_calls.append(kwargs)
            return super().generate_structured(**kwargs)
    class Embed(HashEmbedder):
        def __init__(self, settings):
            pass
        def embed(self, texts):
            embeds.append(len(texts))
            return super().embed(texts)
    monkeypatch.setattr(llm_provider,"build_pipeline_llm",lambda settings:Model(p))
    monkeypatch.setattr(pipeline,"OpenAIEmbedder",Embed)
    m=LegalGraphRAG.from_settings(s)
    try:
        assert m.store.profile.fingerprint==p.fingerprint
        root=s.artifact_dir/p.fingerprint
        assert (root/"profile.json").exists() and (root/"validation.json").exists()
        assert len(list(root.glob("*/vectors.json")))==1
        before=(root/"profile.json").stat().st_mtime_ns
        call_count=len(profile_calls)
        assert call_count>0 and len(embeds)==1
    finally:
        m.close()
    m=LegalGraphRAG.from_settings(s)
    m.close()
    assert len(profile_calls)==call_count and len(embeds)==1
    assert (root/"profile.json").stat().st_mtime_ns==before
    # Existing ask path still functions after automatic initialization.
    m=LegalGraphRAG.from_settings(s)
    try:
        assert m.ask("Can qualified applicants receive a grant?")["citations"]
    finally:
        m.close()
    assert len(profile_calls)==call_count
    # Changing RDF input bytes creates a distinct artifact namespace.
    with s.kg_ttl_path.open("a",encoding="utf-8") as handle:
        handle.write("\n# new dataset revision\n")
    m=LegalGraphRAG.from_settings(s)
    try:
        assert m.store.profile.fingerprint!=p.fingerprint
        new_root=s.artifact_dir/m.store.profile.fingerprint
        assert (new_root/"profile.json").exists()
        assert (root/"profile.json").stat().st_mtime_ns==before
        assert len(profile_calls)>call_count
    finally:
        m.close()


@pytest.mark.parametrize("failure",["missing_iri","duplicate_iri","literal_relation","resource_literal"])
def test_retry_only_invalid_batch(tmp_path,failure):
    g,p,u,s=fixture_settings(tmp_path,profile_batch_size=100,profile_validation_retries=1)
    class Model(MockLLM):
        def __init__(self):
            super().__init__(p); self.calls=[]
        def generate_structured(self,**kwargs):
            self.calls.append(kwargs["payload"])
            result=super().generate_structured(**kwargs)
            stage=kwargs["payload"]["stage"]
            first_of_stage=sum(x["stage"]==stage for x in self.calls)==1
            target="class" if failure=="missing_iri" else "property"
            if stage==target and first_of_stage:
                if failure=="missing_iri":
                    result.data["classes"].pop()
                elif failure=="duplicate_iri":
                    result.data["properties"].append(result.data["properties"][0])
                elif failure=="literal_relation":
                    next(r for r in result.data["properties"] if r["uri"]==u("g"))["roles"]=["semantic"]
                else:
                    next(r for r in result.data["properties"] if r["uri"]==u("i"))["roles"]=["literal"]
            return result
    model=Model()
    got=build_profile(g,p.fingerprint,model,s)
    assert got.fingerprint==p.fingerprint and got.domain_context==p.domain_context
    assert {r.uri:r for r in got.classes}=={r.uri:r for r in p.classes}
    expected={r.uri:r for r in p.properties}
    for row in got.properties:
        if row.uri==u("z"):assert row.roles==["unknown"]  # unused; no LLM call
        else:assert row.model_dump(exclude={"rationale"})==expected[row.uri].model_dump(exclude={"rationale"})
    assert len(model.calls)==3
    retry=next(i for i,c in enumerate(model.calls) if "validation_feedback" in c)
    assert model.calls[retry-1]["requested_classes"]==model.calls[retry]["requested_classes"]
    assert model.calls[retry-1]["requested_properties"]==model.calls[retry]["requested_properties"]


def test_exhausted_retry_is_not_cached(tmp_path):
    g,p,u,s=fixture_settings(tmp_path,profile_batch_size=100,profile_validation_retries=1)
    class Bad(MockLLM):
        def generate_structured(self,**kwargs):
            result=super().generate_structured(**kwargs)
            if kwargs["payload"]["stage"]=="property":result.data["properties"].pop()
            return result
    model=Bad(p)
    with pytest.raises(ValueError,match="failed validation after 2 attempts"):
        prepare_graph(s,llm=model,allow_profile_build=True)
    assert len(model.stages)==3
    assert not (s.artifact_dir/p.fingerprint/"profile.json").exists()


def test_unusable_profile_does_not_poison_cache(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    original=MockLLM(p)
    store,report,root=prepare_graph(s,llm=original,allow_profile_build=True)
    assert report["usable"]
    saved=(root/"profile.json").read_bytes()
    mapping=p.model_copy(deep=True)
    for row in mapping.properties:
        if "source_text" in row.roles:
            row.roles=["description"]
    _,report,_=prepare_graph(s,llm=MockLLM(mapping),allow_profile_build=True,force_profile=True)
    assert not report["usable"]
    assert (root/"profile.json").read_bytes()==saved


def test_pinned_profile_never_overwrites_automatic_cache(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    _,report,root=prepare_graph(s,llm=MockLLM(p),allow_profile_build=True)
    assert report["usable"]
    saved=(root/"profile.json").read_bytes()
    pinned=p.model_copy(update={"domain_context":"Explicit frozen mapping"})
    path=tmp_path/"pinned.json";path.write_text(pinned.model_dump_json(),encoding="utf-8")
    guard=Mock()
    store,_,_=prepare_graph(s.model_copy(update={"profile_path":path}),llm=guard,allow_profile_build=True)
    assert store.profile.domain_context==pinned.domain_context
    guard.generate_structured.assert_not_called()
    assert (root/"profile.json").read_bytes()==saved


def test_strict_mode_keeps_previous_preparation_contract(tmp_path,monkeypatch):
    from app.llm import llm_provider
    g,p,u,s=fixture_settings(tmp_path,auto_prepare=False)
    guard=Mock(side_effect=AssertionError("Should not call LLM before prepared"))
    monkeypatch.setattr(llm_provider,"build_pipeline_llm",guard)
    with pytest.raises(RuntimeError,match="No cached ontology profile"):
        LegalGraphRAG.from_settings(s)
    guard.assert_not_called()
    assert not (s.artifact_dir/p.fingerprint/"profile.json").exists()
