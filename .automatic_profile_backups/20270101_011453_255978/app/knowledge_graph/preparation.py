"""One offline preparation command, one cache per dataset/profile/embedding configuration."""
from pathlib import Path
import json
from app.knowledge_graph.rdf_loader import load_rdf
from app.knowledge_graph.ontology_profiler import build_profile,read_profile
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.graph_validator import validate_graph
from app.indexing.vector_store import *

def prepare_graph(settings,*,llm=None,allow_profile_build=False,force_profile=False):
    g,fp=load_rdf(combined=settings.kg_ttl_path,ontology=settings.ontology_path,abox=settings.abox_path)
    root=settings.artifact_dir/fp;root.mkdir(parents=True,exist_ok=True)
    cached=root/"profile.json"
    if settings.profile_path:
        p=read_profile(settings.profile_path,g,fp)
    elif cached.exists() and not force_profile:
        p=read_profile(cached,g,fp)
    elif allow_profile_build:
        owns_llm=llm is None
        if owns_llm:
            from app.llm.llm_provider import build_pipeline_llm
            llm=build_pipeline_llm(settings)
        try:p=build_profile(g,fp,llm,settings)
        finally:
            if owns_llm and hasattr(llm,"close"):llm.close()
    else:
        raise RuntimeError("No cached ontology profile. Run scripts.prepare first.")
    if allow_profile_build:
        tmp=cached.with_suffix(".tmp");tmp.write_text(p.model_dump_json(indent=2),encoding="utf-8");tmp.replace(cached)
    store=GraphStore(g,p,settings)
    report=validate_graph(store)
    if allow_profile_build:
        (root/"validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return store,report,root

def open_index(settings,store,root,embedder,*,prepare=False,reset=False):
    identity=index_identity(store,settings,embedder.name)
    root=root/identity;path=root/"vectors.json"
    if path.exists():
        vectors=load_vectors(path,store,identity)
    elif prepare:
        vectors=make_vectors(store,embedder);save_vectors(path,identity,vectors)
    else:raise RuntimeError("Missing embedding cache. Run scripts.prepare with the same settings.")
    if settings.index_backend=="memory":index=MemoryConceptIndex(store,vectors)
    else:index=WeaviateConceptIndex(settings,store,vectors,identity,prepare=prepare,reset=reset)
    return index,vectors,identity
