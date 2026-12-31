"""Shared preparation for CLI, API startup, and explicit offline experiments."""
from pathlib import Path
import json
from app.knowledge_graph.rdf_loader import load_rdf
from app.knowledge_graph.ontology_profiler import build_profile,read_profile
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.graph_validator import validate_graph
from app.knowledge_graph.profile_constraints import validate_operational_profile,audit_projection
from app.indexing.vector_store import *

def prepare_graph(settings,*,llm=None,allow_profile_build=False,force_profile=False):
    g,fp=load_rdf(combined=settings.kg_ttl_path,ontology=settings.ontology_path,abox=settings.abox_path)
    root=settings.artifact_dir/fp;root.mkdir(parents=True,exist_ok=True)
    cached=root/"profile.json"
    generated=False
    profile_audit={}
    if settings.profile_path:
        p=read_profile(settings.profile_path,g,fp)
    elif cached.exists() and not force_profile:
        p=read_profile(cached,g,fp)
        if allow_profile_build:
            try:validate_operational_profile(g,p)
            except ValueError as exc:
                raise ValueError(f"Cached automatic profile fails strict validation; run scripts.prepare --inspect-only --force-profile or use a separate ARTIFACT_DIR: {exc}") from exc
    elif allow_profile_build:
        owns_llm=llm is None
        if owns_llm:
            from app.llm.llm_provider import build_pipeline_llm
            llm=build_pipeline_llm(settings)
        try:
            p=build_profile(g,fp,llm,settings,audit=profile_audit)
            generated=True
        finally:
            if owns_llm and hasattr(llm,"close"):llm.close()
    else:
        raise RuntimeError("No cached ontology profile. Run scripts.prepare first.")
    store=GraphStore(g,p,settings)
    report=validate_graph(store)
    if allow_profile_build and not settings.profile_path:
        projection=audit_projection(store)
        report["profile_operational"]=projection
        if not projection["passed"]:
            report["usable"]=False
            report["warnings"].append("Strict profile rejected: classified evidence links failed navigation projection.")
        if generated:
            profile_audit["projection"]=projection
            audit_path=root/("profile_audit.json" if report["usable"] else "profile_audit_failed.json")
            audit_path.write_text(json.dumps(profile_audit,ensure_ascii=False,indent=2),encoding="utf-8")
    if allow_profile_build:
        # Do not replace a valid cached profile with an unusable new one.
        # A pinned external mapping remains a separate, explicit input.
        # Reusing it cannot overwrite the automatically generated cache.
        if report["usable"] and generated:
            tmp=cached.with_suffix(".tmp");tmp.write_text(p.model_dump_json(indent=2),encoding="utf-8");tmp.replace(cached)
        # Keep an unsuccessful build diagnostic separate from the successful cache.
        validation_path=root/("validation.json" if report["usable"] else "validation_failed.json")
        if not settings.profile_path:
            validation_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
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
