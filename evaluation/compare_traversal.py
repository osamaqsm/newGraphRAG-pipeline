"""Paired retrieval-only A/B/C using archived plans/seeds and shared query embeddings."""
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from app.config import Settings
from app.indexing.vector_store import OpenAIEmbedder, index_identity, load_vectors
from app.knowledge_graph.preparation import prepare_graph
from app.pipeline import candidate_debug
from app.retrieval.query_planner import Plan
from app.retrieval.graph_traversal import graph_search
from app.retrieval.sparql_traversal import SparqlTraversalView
from app.retrieval.dependency_expansion import expand_dependencies
from app.retrieval.evidence_retrieval import discover_evidence
from app.retrieval.evidence_ranking import rank_and_merge, shortlist
from evaluation.provenance import validate_paths
from evaluation.run import score_sources
from evaluation.result_format import (digest, load_archive, details_path, missing_groups,
                                      mean, now, write_json, display_numbers)

METHODS = {"A_python":("python",False), "B_sparql":("sparql",False),
           "C_adaptive_sparql":("sparql",True)}
CONFIG_KEYS = ("legal_mode","semantic_traversal_enabled","paired_semantic_ablation",
    "descriptor_char_budget","evidence_window_tokens","evidence_window_overlap",
    "vector_candidates","bm25_candidates","rrf_k","graph_seeds_per_issue","beam_width",
    "max_semantic_hops","dependency_depth","max_reference_depth","max_structural_depth",
    "path_decay","max_edges_per_issue","max_dependency_nodes","max_source_expansions",
    "paths_per_evidence","evidence_candidates","evidence_context_budget","max_atomic_issues")
STAGES = ("reached","candidate_at_5","shortlist")


def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
                                    separators=(",",":"),allow_nan=False).encode()).hexdigest()


def freeze_question(q, row, store, settings):
    """Preserve archived plan AND exact seed order and scores. Never inspect gold."""
    if row["question"]!=q["question"] or row["id"]!=q["id"]:
        raise ValueError("Archived question mismatch")
    ret=row["result"]["retrieval"]
    if ret["question"]!=q["question"]:
        raise ValueError("Archived retrieval question mismatch")
    plan=Plan.model_validate(ret["plan"])
    if not 1<=len(plan.atomic_issues)<=settings.max_atomic_issues:
        raise ValueError("Invalid number of archived issues")
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    diagnostics=ret["diagnostics"]["issues"]
    if set(issues)!=set(diagnostics):
        raise ValueError("Archived plan and seed issues differ")
    seeds={}
    for i,issue in issues.items():
        if any(not x.strip() for x in (issue.issue,issue.semantic_query,issue.lexical_query)):
            raise ValueError("Empty archived query")
        raw=diagnostics[i]["seed_scores"]
        if not isinstance(raw,dict) or len(raw)>settings.graph_seeds_per_issue:
            raise ValueError("Invalid archived seed set")
        ss=list(raw.items())
        if any(u not in store.descriptors or isinstance(v,bool) or not isinstance(v,(int,float))
               or not math.isfinite(v) or not 0<=v<=1 for u,v in ss):
            raise ValueError("Unknown seed or invalid seed score")
        seeds[i]=ss
    return plan,issues,seeds


def issue_text(issue):
    # Keep byte-identical query construction to LegalGraphRAG._retrieve.
    return "\n".join([issue.issue,issue.semantic_query,*issue.provided_facts,*issue.constraints])


def run_method(name, store, vectors, settings, issues, seeds, query_vectors):
    """No planner, index search, evidence-selection LLM, answer generator or judge."""
    backend, adaptive=METHODS[name]
    view=store if backend=="python" else SparqlTraversalView(store,adaptive=adaptive)
    common=settings.model_copy(update={"traversal_backend":backend,"evidence_policy":"legacy"})
    start=time.perf_counter()
    per_issue={}; diagnostics={}
    for i in issues:
        before=view.diagnostics() if backend=="sparql" else None
        paths, gd=graph_search(view,vectors,query_vectors[i],seeds[i],common)
        deps, dd=expand_dependencies(view,paths,common)
        candidates, ed=discover_evidence(view,vectors,query_vectors[i],[*paths,*deps],i,common)
        per_issue[i]=candidates
        diagnostics[i]={"seed_scores":dict(seeds[i]),**gd,**dd,**ed}
        if before is not None:
            diagnostics[i].update({k:v-before[k] for k,v in view.diagnostics().items()})
    ranked=rank_and_merge(per_issue,issues,query_vectors,vectors,common)
    limited,used=shortlist(ranked,common)
    elapsed=time.perf_counter()-start
    # Validate every ranked candidate, not only selected paths. No empty-pool success claim.
    debug_pool=[candidate_debug(c) for c in ranked]
    checked=validate_paths(store,{"retrieval":{"diagnostics":{"issues":diagnostics},
                         "candidate_pool":debug_pool,"selected":[]},"citations":[]},
                         common.semantic_traversal_enabled)
    trace=[{"id":x["evidence"]["id"],"source_uri":x["evidence"]["source_uri"],
            "score":x["score"],"paths":x["paths"],"issue_ids":x["issue_ids"],
            "graph_scores":x["graph_scores"],"legal_dependency":x["legal_dependency"],
            "legal_roles":x["legal_roles"]} for x in debug_pool]
    return {"backend":backend,"frontier_policy":"adaptive" if adaptive else "original",
            "ranked_evidence":trace,
            "shortlist_evidence":[{"alias":alias,**candidate_debug(c)} for alias,c,_ in limited],
            "shortlist_tokens":used,"diagnostics":diagnostics,
            "candidate_provenance_valid":checked["candidate_provenance_valid"],
            "latency_seconds":elapsed,
            "ranked_digest":sha(trace),
            "shortlist_digest":sha([c.evidence.id for _,c,_ in limited])}


def evaluate_retrieval(raw, gold):
    # Only here, after graph retrieval, are expected sources used.
    ranked=list(dict.fromkeys(x["source_uri"] for x in raw["ranked_evidence"]))
    short=list(dict.fromkeys(x["evidence"]["source_uri"] for x in raw["shortlist_evidence"]))
    scores={"reached":score_sources(gold,ranked),
            "candidate_at_5":score_sources(gold,short[:5]),"shortlist":score_sources(gold,short)}
    return {"backend":raw["backend"],"frontier_policy":raw["frontier_policy"],**scores,
            "ranked_evidence_count":len(raw["ranked_evidence"]),
            "reached_source_count":len(ranked),"shortlist_source_count":len(short),
            "shortlisted_sources":short,"missing_reached_groups":missing_groups(gold,ranked),
            "missing_shortlist_groups":missing_groups(gold,short),
            "candidate_provenance_valid":raw["candidate_provenance_valid"],
            "latency_seconds":raw["latency_seconds"],"shortlist_tokens":raw["shortlist_tokens"],
            "issues":{i:{k:v for k,v in d.items() if k!="seed_scores" and k!="missing_reference_sources"}
                      for i,d in raw["diagnostics"].items()}}


def compare_question(q, row, store, vectors, settings, embedder):
    plan,issues,seeds=freeze_question(q,row,store,settings)
    start=time.perf_counter()
    vecs=embedder.embed([issue_text(i) for i in issues.values()])
    if len(vecs)!=len(issues) or any(not v or not all(math.isfinite(x) for x in v) for v in vecs):
        raise ValueError("Invalid query embeddings")
    query_vectors=dict(zip(issues,vecs))
    emb_seconds=time.perf_counter()-start
    inputs={"plan":plan.model_dump(),"seeds":seeds,"query_vectors":query_vectors}
    key=sha(inputs)
    traces={}; outcomes={}
    gold=q.get("required_source_groups",[])
    # Run all methods against the same in-memory inputs. Failures remain visible.
    # All methods use fresh views; fixed order and warm-cache effects mean
    # latency is descriptive, not a randomized timing benchmark.
    for name in METHODS:
        try:
            trace=run_method(name,store,vectors,settings,issues,seeds,query_vectors)
            traces[name]=trace
            outcomes[name]=evaluate_retrieval(trace,gold)
        except Exception as exc:
            outcomes[name]={"error":f"{type(exc).__name__}: {exc}"}
    a,b=traces.get("A_python"),traces.get("B_sparql")
    parity=({"ranked_candidates_scores_paths_identical":a["ranked_digest"]==b["ranked_digest"],
             "shortlist_identical":a["shortlist_digest"]==b["shortlist_digest"]}
            if a is not None and b is not None else None)
    record={"id":q["id"],"category":q.get("category"),"question":q["question"],
            "expected_status":q.get("expected_status","answerable"),
            "required_source_groups":gold,"frozen_input_sha256":key,
            "issue_count":len(issues),"seed_counts":{i:len(s) for i,s in seeds.items()},
            "embedding_seconds":emb_seconds,"methods":outcomes,"A_B_parity":parity}
    audit={"id":q["id"],"frozen_input_sha256":key,**inputs,"methods":traces}
    return record,audit


def summarize(rows, requested):
    paired=[r for r in rows if "error" not in r and all("error" not in r["methods"][name] for name in METHODS)]
    summaries={}
    for method in METHODS:
        values=[r["methods"][method] for r in paired]
        all_issues=[d for v in values for d in v["issues"].values()]
        grades={stage:{metric:mean([v[stage][metric] for v in values])
                       for metric in ("recall","precision","mrr","coverage")} for stage in STAGES}
        grades.update({
            "candidate_provenance_valid":mean([v["candidate_provenance_valid"] for v in values]),
            "mean_latency_seconds":mean([v["latency_seconds"] for v in values]),
            "mean_ranked_evidence_count":mean([v["ranked_evidence_count"] for v in values]),
            "mean_shortlist_tokens":mean([v["shortlist_tokens"] for v in values]),
            "mean_reached_concepts_per_issue":mean([i["reached_concepts"] for i in all_issues]),
            "mean_examined_semantic_edges_per_issue":mean([i["examined_semantic_edges"] for i in all_issues]),
            "mean_source_states_expanded_per_issue":mean([i["source_states_expanded"] for i in all_issues]),
            "source_budget_exhaustion_rate":mean([i["source_budget_exhausted"] for i in all_issues]),
            "mean_graph_reached_evidence_per_issue":mean([i["graph_reached_evidence"] for i in all_issues]),
            "mean_sparql_query_seconds_per_issue":mean([i.get("sparql_query_seconds") for i in all_issues])})
        grades["questions_failed"]=sum("error" in r or "error" in r["methods"][method] for r in rows)
        summaries[method]=grades
    def delta(m1,m2,n):
        x=summaries[m1][n]["recall"];y=summaries[m2][n]["recall"]
        return x-y if x is not None and y is not None else None
    types=defaultdict(list)
    for r in paired:types[r.get("category") or "unspecified"].append(r)
    return {"questions_requested":requested,"questions_processed":len(rows),
            "complete_pairs":len(paired),"failed_pairs":len(rows)-len(paired),
            "answerable_retrieval_pairs":sum(bool(r["required_source_groups"]) for r in paired),
            "retrieval":summaries,"A_B_parity":{
               "compared_pairs":len(paired),
               "identical_ranked_candidates_scores_paths":sum(r["A_B_parity"]["ranked_candidates_scores_paths_identical"] for r in paired),
               "identical_shortlists":sum(r["A_B_parity"]["shortlist_identical"] for r in paired)},
            "recall_delta":{"B_minus_A":{n:delta("B_sparql","A_python",n) for n in STAGES},
                            "C_minus_B":{n:delta("C_adaptive_sparql","B_sparql",n) for n in STAGES}},
            "by_test_type":{category:{"count":len(rs),**{method:{
                "reached_recall":mean([r["methods"][method]["reached"]["recall"] for r in rs]),
                "shortlist_recall":mean([r["methods"][method]["shortlist"]["recall"] for r in rs])}
                for method in METHODS}} for category,rs in types.items()}}


def validate_replay(raw, benchmark_hash, store, settings):
    if raw.get("benchmark_sha256")!=benchmark_hash or raw.get("dataset_fingerprint")!=store.profile.fingerprint:
        raise ValueError("Archive benchmark or KG fingerprint mismatch")
    if raw.get("mode")!="graph_only" or raw.get("evidence_ranking_mode")!="graph_only":
        raise ValueError("Replay must come from graph_only evaluation")
    if raw.get("embedding_model")!=settings.openai_embedding_model:
        raise ValueError("Archived embedding model differs from configured embedding model")
    archived=raw.get("retrieval_config",{})
    current=settings.model_dump()
    mismatches=[k for k in CONFIG_KEYS if k not in archived or archived[k]!=current[k]]
    if mismatches:
        raise ValueError("Archived retrieval settings differ: "+", ".join(mismatches))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark","replay","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--question-id",action="append")
    a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error("--limit must be positive")
    side=details_path(a.output)
    if a.output.exists() or side.exists() or any(x.resolve() in {a.benchmark.resolve(),a.replay.resolve()} for x in (a.output,side)):
        p.error("Choose unused output and sidecar names")
    b=json.loads(a.benchmark.read_bytes())
    if isinstance(b,dict) and b.get("article_source_map") is not None:
        p.error("This comparison requires source-group benchmark, not historical article projection")
    qs=b["questions"] if isinstance(b,dict) else b
    if a.question_id:
        ids=set(a.question_id);qs=[q for q in qs if q["id"] in ids]
        if {q["id"] for q in qs}!=ids:p.error("Unknown question ID")
    if a.limit:qs=qs[:a.limit]
    raw=load_archive(a.replay); bh=digest(a.benchmark)
    archive={r["id"]:r for r in raw["rows"]}
    if len(archive)!=len(raw["rows"]) or len({q["id"] for q in qs})!=len(qs):
        p.error("Duplicate question or archive IDs")
    if any(q["id"] not in archive or "result" not in archive[q["id"]] for q in qs):
        p.error("Archive does not contain completed results for every requested question")
    s=Settings(legal_mode=True,evidence_ranking_mode="graph_only",semantic_traversal_enabled=True,
               paired_semantic_ablation=False,traversal_backend="python",evidence_policy="legacy",evidence_ordering="original")
    store,report,root=prepare_graph(s)
    if not report["usable"]:p.error("KG lacks usable graph-reachable evidence")
    if isinstance(b,dict) and b.get("expected_kg_fingerprint") not in (None,store.profile.fingerprint):
        p.error("Benchmark KG fingerprint mismatch")
    validate_replay(raw,bh,store,s)
    # Validate every requested plan and seed before incurring any API usage.
    for q in qs:freeze_question(q,archive[q["id"]],store,s)
    # No Weaviate connection or embedding cache rebuild: the seeds are archived.
    identity=index_identity(store,s,s.openai_embedding_model)
    vectors=load_vectors(root/identity/"vectors.json",store,identity)
    created=now();rows=[];audits=[]
    metadata={"schema_version":"legal-graphrag-retrieval-comparison.v1","created_at_utc":created,
              "dataset_fingerprint":store.profile.fingerprint,"index_id":identity,
              "embedding_model":s.openai_embedding_model,"mode":"graph_only",
              "benchmark":{"name":b.get("name") if isinstance(b,dict) else None,
                           "version":b.get("version") if isinstance(b,dict) else None,
                           "path":str(a.benchmark),"sha256":bh,"frozen":True},
              "frozen_comparison_settings":{k:getattr(s,k) for k in CONFIG_KEYS},
              "replay":{"path":str(a.replay),"sha256":digest(a.replay),
                        "plan_and_seeds":"archived","query_vectors":"re-embedded once per question, shared exactly",
                        "llm_judge_calls":0,"answer_generation_calls":0,"evidence_selection_llm_calls":0,
                        "query_planning_calls":0,"concept_linking_calls":0},
              "methods":{k:{"engine":v[0],"frontier":"adaptive" if v[1] else "original"} for k,v in METHODS.items()}}
    embedder=OpenAIEmbedder(s)
    def checkpoint(complete):
        write_json(side,{**metadata,"rows":audits})
        write_json(a.output,display_numbers({**metadata,"execution_integrity":{"status":"complete" if complete else "running",
                  "common_inputs":True,"checkpoint_resume_enabled":False,"backend_fallback":False},
                  "summary":summarize(rows,len(qs)),"results":rows,
                  "embedding_input_tokens":embedder.tokens,
                  "audit":{"details_file":side.name,"sha256":digest(side)}}))
    try:
        for q in qs:
            try:
                record,audit=compare_question(q,archive[q["id"]],store,vectors,s,embedder)
                rows.append(record);audits.append(audit)
            except Exception as exc:
                rows.append({"id":q["id"],"question":q["question"],"category":q.get("category"),
                             "error":f"{type(exc).__name__}: {exc}"})
            print(f"{len(rows)}/{len(qs)} {q['id']} "+("error" if "error" in rows[-1] else
                  " ".join(name+":"+("error" if "error" in rows[-1]["methods"][name] else "ok") for name in METHODS)),flush=True)
            checkpoint(False)
        checkpoint(True)
        print(json.dumps(summarize(rows,len(qs)),ensure_ascii=False,indent=2))
    finally:embedder.close()

if __name__=="__main__":
    main()
