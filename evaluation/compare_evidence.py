"""Offline evidence-policy ablation on the exact archived adaptive SPARQL pool."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from app.config import Settings
from app.indexing.representation import token_count
from app.indexing.vector_store import index_identity
from app.knowledge_graph.models import Candidate, Path as GraphPath, Step
from app.knowledge_graph.preparation import prepare_graph
from app.pipeline import candidate_debug
from app.retrieval.evidence_ranking import shortlist
from app.retrieval.evidence_packing import pack_evidence
from app.retrieval.path_coverage_shortlist import shortlist_diagnostics
from app.retrieval.query_planner import Plan
from evaluation.compare_traversal import CONFIG_KEYS,sha
from evaluation.provenance import validate_paths
from evaluation.result_format import (digest, details_path, missing_groups, mean,
                                      now, write_json, display_numbers)
from evaluation.run import score_sources

POLICIES=("legacy","compact","coverage")
SCHEMA="legal-graphrag-evidence-comparison.v1"


def load_comparison(path):
    """Read the completed compact report and verify its exact linked audit."""
    path=Path(path)
    compact=json.loads(path.read_bytes())
    if compact.get("schema_version")!="legal-graphrag-retrieval-comparison.v1":
        raise ValueError("Expected compact output of evaluation.compare_traversal")
    if compact.get("execution_integrity",{}).get("status")!="complete":
        raise ValueError("Traversal comparison is incomplete")
    audit=compact["audit"];name=audit["details_file"]
    if Path(name).name!=name or name in (".",".."):
        raise ValueError("Invalid audit filename")
    side=path.parent/name
    if digest(side)!=audit["sha256"]:
        raise ValueError("Traversal audit checksum mismatch")
    raw=json.loads(side.read_bytes())
    for k in ("dataset_fingerprint","index_id","embedding_model","mode","benchmark","frozen_comparison_settings"):
        if compact.get(k)!=raw.get(k):
            raise ValueError(f"Traversal audit metadata mismatch: {k}")
    if raw["mode"]!="graph_only":
        raise ValueError("Evidence ablation requires graph_only archive")
    return compact,raw


def rebuild_candidates(row, store, settings):
    """Restore immutable evidence from the same prepared KG and archived paths."""
    inputs={k:row[k] for k in ("plan","seeds","query_vectors")}
    if sha(inputs)!=row["frozen_input_sha256"]:
        raise ValueError("Frozen plan/seed/vector checksum mismatch")
    plan=Plan.model_validate(row["plan"])
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    if not issues or set(issues)!=set(row["seeds"]) or set(issues)!=set(row["query_vectors"]):
        raise ValueError("Frozen issue identity mismatch")
    trace=row["methods"]["C_adaptive_sparql"]
    if trace["backend"]!="sparql" or trace["frontier_policy"]!="adaptive":
        raise ValueError("Archived method is not adaptive SPARQL")
    if sha(trace["ranked_evidence"])!=trace["ranked_digest"]:
        raise ValueError("Ranked evidence digest mismatch")
    if trace.get("candidate_provenance_valid") is False:
        raise ValueError("Archived candidate provenance failed")
    diag=trace["diagnostics"]
    if set(diag)!=set(issues) or any(list(diag[i]["seed_scores"].items())!=[tuple(v) for v in row["seeds"][i]] for i in issues):
        raise ValueError("Archived seed association mismatch")
    candidates=[];seen=set()
    for x in trace["ranked_evidence"]:
        eid=x["id"]
        if eid in seen or eid not in store.evidence:
            raise ValueError("Duplicate or unknown archived evidence")
        seen.add(eid);e=store.evidence[eid]
        if e.source_uri!=x["source_uri"] or not set(x["issue_ids"])<=set(issues):
            raise ValueError("Evidence source or issue mismatch")
        paths=[GraphPath(seed_uri=p["seed_uri"],node_uri=p["node_uri"],score=p["score"],
                    steps=tuple(Step(**s) for s in p["steps"]),visited=tuple(p["visited"]),
                    dependency=p["dependency"]) for p in x["paths"]]
        c=Candidate(evidence=e,paths=paths,issue_ids=set(x["issue_ids"]),
                    per_issue_scores=dict(x["graph_scores"]),score=x["score"],
                    priority=x["legal_dependency"],legal_roles=set(x["legal_roles"]))
        if set(c.per_issue_scores)!=c.issue_ids:
            raise ValueError("Candidate graph scores and issue IDs differ")
        candidates.append(c)
    checked=validate_paths(store,{"retrieval":{"diagnostics":{"issues":diag},
                           "candidate_pool":[candidate_debug(c) for c in candidates],"selected":[]},
                           "citations":[]},settings.semantic_traversal_enabled)
    if checked["candidate_provenance_valid"] is False:
        raise ValueError("Archived paths do not validate against current KG")
    # Recreate baseline before comparing policies, preventing drift in tokenizer,
    # metadata, settings, or reconstruction from confounding the experiment.
    baseline,used=shortlist(candidates,settings.model_copy(update={"evidence_policy":"legacy"}),issues)
    if sha([c.evidence.id for _,c,_ in baseline])!=trace["shortlist_digest"] or used!=trace["shortlist_tokens"]:
        raise ValueError("Legacy shortlist or token budget differs from archived experiment")
    return candidates,issues,trace,checked["candidate_provenance_valid"]


def run_one(q,row,store,settings,policies=POLICIES):
    candidates,issues,trace,valid=rebuild_candidates(row,store,settings)
    outcomes={};audit={};shortlists={}
    # Exactly the same candidate objects, order, graph scores and input budget.
    # No ranking policy can access q/gold; evaluation occurs after shortlist.
    for pol in policies:
        config=settings.model_copy(update={"evidence_policy":pol})
        start=time.perf_counter()
        limited,used=shortlist(candidates,config,issues)
        elapsed=time.perf_counter()-start
        shortlists[pol]=limited
        payloads=[p for _,_,p in limited]
        packed=pack_evidence(payloads,"candidates",config)
        actual=list(dict.fromkeys(c.evidence.source_uri for _,c,_ in limited))
        reached=list(dict.fromkeys(c.evidence.source_uri for c in candidates))
        gold=q.get("required_source_groups",[])
        outcomes[pol]={"reached":score_sources(gold,reached),
                       "candidate_at_5":score_sources(gold,actual[:5]),
                       "shortlist":score_sources(gold,actual),
                       "shortlist_evidence_count":len(limited),"shortlist_source_count":len(actual),
                       "shortlist_tokens":used,
                       "unpacked_equivalent_tokens":sum(token_count(json.dumps(p,ensure_ascii=False))+8 for p in payloads),
                       "shortlisted_sources":actual,
                       "missing_shortlist_groups":missing_groups(gold,actual),
                       "candidate_provenance_valid":valid,
                       "selection_latency_seconds":elapsed}
        audit[pol]={"shortlisted_evidence":[{"alias":a,**candidate_debug(c)} for a,c,_ in limited],
                    "llm_evidence_fragment":packed,"shortlist_tokens":used}
    if "path_coverage" in shortlists and "compact" in shortlists:
        diag=shortlist_diagnostics(candidates,shortlists["compact"],shortlists["path_coverage"],settings)
        a=set(outcomes["compact"]["shortlisted_sources"]);b=set(outcomes["path_coverage"]["shortlisted_sources"])
        outcomes["path_coverage"]["changes_vs_compact"]={**diag,
            "added_sources":sorted(b-a),"removed_sources":sorted(a-b)}
    return {"id":q["id"],"category":q.get("category"),"question":q["question"],
            "expected_status":q.get("expected_status","answerable"),
            "required_source_groups":q.get("required_source_groups",[]),
            "frozen_input_sha256":row["frozen_input_sha256"],"ranked_pool_sha256":trace["ranked_digest"],
            "ranked_evidence_count":len(candidates),"methods":outcomes}, \
           {"id":q["id"],"frozen_input_sha256":row["frozen_input_sha256"],
            "ranked_pool_sha256":trace["ranked_digest"],"methods":audit}


def summarize(rows,requested,policies=POLICIES):
    complete=[r for r in rows if "error" not in r]
    types=defaultdict(list)
    for r in complete:types[r.get("category") or "unspecified"].append(r)
    scores={}
    for pol in policies:
        vals=[r["methods"][pol] for r in complete]
        scores[pol]={stage:{k:mean([v[stage][k] for v in vals]) for k in ("recall","precision","mrr","coverage")}
                     for stage in ("reached","candidate_at_5","shortlist")}
        scores[pol].update({f"mean_{k}":mean([v[k] for v in vals]) for k in
                           ("shortlist_evidence_count","shortlist_source_count","shortlist_tokens",
                            "unpacked_equivalent_tokens","selection_latency_seconds")})
        scores[pol]["candidate_provenance_valid"]=mean([v["candidate_provenance_valid"] for v in vals])
        scores[pol]["missing_shortlist_groups"]=sum(len(v["missing_shortlist_groups"]) for v in vals)
    def delta(a,b):
        x=scores[a]["shortlist"]["recall"];y=scores[b]["shortlist"]["recall"]
        return x-y if x is not None and y is not None else None
    extra={}
    if "path_coverage" in policies:
        pairs=[(r["methods"]["compact"]["shortlist"]["recall"],
                r["methods"]["path_coverage"]["shortlist"]["recall"]) for r in complete
               if r["methods"]["compact"]["shortlist"]["recall"] is not None]
        extra={"path_coverage_vs_compact":{
            "recall_delta":delta("path_coverage","compact"),
            "questions_improved":sum(b>a+1e-12 for a,b in pairs),
            "questions_regressed":sum(b<a-1e-12 for a,b in pairs),
            "questions_unchanged":sum(abs(b-a)<=1e-12 for a,b in pairs),
            "protected_retained_all":all(r["methods"]["path_coverage"]["changes_vs_compact"]["protected_retained"] for r in complete) if complete else None,
            "mean_objective_gain":mean([r["methods"]["path_coverage"]["changes_vs_compact"]["improved_objective"]-
                 r["methods"]["path_coverage"]["changes_vs_compact"]["baseline_objective"] for r in complete])}}
    return {**extra,"questions_requested":requested,"questions_processed":len(rows),
            "complete_pairs":len(complete),"failed_pairs":len(rows)-len(complete),
            "answerable_pairs":sum(bool(r["required_source_groups"]) for r in complete),
            "retrieval":scores,
            "shortlist_recall_delta":{"compact_minus_legacy":delta("compact","legacy"),
                                      "coverage_minus_compact":delta("coverage","compact"),
                                      "coverage_minus_legacy":delta("coverage","legacy")},
            "by_test_type":{category:{"count":len(rs),**{p:{"shortlist_recall":mean([r["methods"][p]["shortlist"]["recall"] for r in rs])}
                            for p in policies}} for category,rs in types.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark","replay","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--question-id",action="append")
    parser.add_argument("--include-path-coverage",action="store_true",help="Include rank-preserving path-coverage policy in the frozen comparison")
    a=parser.parse_args()
    policies=(*POLICIES,"path_coverage") if a.include_path_coverage else POLICIES
    if a.limit is not None and a.limit<1:parser.error("Positive --limit required")
    side=details_path(a.output)
    if a.output.exists() or side.exists() or any(p.resolve() in {a.benchmark.resolve(),a.replay.resolve()} for p in (side,a.output)):
        parser.error("Choose unused output and sidecar")
    compact,raw=load_comparison(a.replay)
    bh=digest(a.benchmark);bench=json.loads(a.benchmark.read_bytes())
    if compact["benchmark"]["sha256"]!=bh:parser.error("Benchmark SHA mismatch")
    qs=bench["questions"] if isinstance(bench,dict) else bench
    if isinstance(bench,dict) and bench.get("article_source_map") is not None:
        parser.error("Source-group benchmark required")
    if a.question_id:
        ids=set(a.question_id);qs=[q for q in qs if q["id"] in ids]
        if {q["id"] for q in qs}!=ids:parser.error("Unknown question ID")
    if a.limit:qs=qs[:a.limit]
    archive={r["id"]:r for r in raw["rows"]}
    report={r["id"]:r for r in compact["results"]}
    if len(archive)!=len(raw["rows"]) or len(report)!=len(compact["results"]) or len({q["id"] for q in qs})!=len(qs):
        parser.error("Duplicate archived or benchmark IDs")
    for q in qs:
        if q["id"] not in archive or "C_adaptive_sparql" not in archive[q["id"]].get("methods",{}):
            parser.error("Missing completed adaptive SPARQL result: "+q["id"])
        if report[q["id"]]["question"]!=q["question"] or report[q["id"]]["frozen_input_sha256"]!=archive[q["id"]]["frozen_input_sha256"]:
            parser.error("Question or frozen input mismatch")
    settings=Settings(legal_mode=True,evidence_ranking_mode="graph_only",semantic_traversal_enabled=True,
                      paired_semantic_ablation=False,traversal_backend="sparql",evidence_policy="legacy",evidence_ordering="original")
    mismatch=[k for k in CONFIG_KEYS if raw["frozen_comparison_settings"].get(k)!=getattr(settings,k)]
    if mismatch:parser.error("Archived settings differ: "+", ".join(mismatch))
    store,validation,_=prepare_graph(settings)
    if not validation["usable"]:parser.error("KG lacks usable evidence")
    if store.profile.fingerprint!=raw["dataset_fingerprint"]:parser.error("KG fingerprint mismatch")
    if isinstance(bench,dict) and bench.get("expected_kg_fingerprint") not in (None,store.profile.fingerprint):
        parser.error("Benchmark KG fingerprint mismatch")
    if index_identity(store,settings,settings.openai_embedding_model)!=raw["index_id"]:
        parser.error("Prepared profile/text-window/tokenizer identity mismatch")
    metadata={"schema_version":SCHEMA,"created_at_utc":now(),"mode":"graph_only",
              "traversal_backend":"sparql","frontier_policy":"adaptive",
              "benchmark":compact["benchmark"],"dataset_fingerprint":store.profile.fingerprint,
              "index_id":raw["index_id"],"frozen_comparison_settings":raw["frozen_comparison_settings"],
              "replay":{"path":str(a.replay),"sha256":digest(a.replay),
                        "audit_sha256":compact["audit"]["sha256"],
                        "ranked_pool":"exact archived adaptive SPARQL candidates and paths",
                        "query_embedding_calls":0,"llm_calls":0,"sparql_calls":0},
              "methods":{"legacy":"original order + per-item metadata",
                         "compact":"original order + lossless shared metadata",
                         "coverage":"graph coverage + lossless shared metadata",
                         **({"path_coverage":"compact baseline + protected issue/dependency anchors + budgeted graph-path local exchange"}
                            if a.include_path_coverage else {})}}
    rows=[];audits=[]
    def checkpoint(complete):
        write_json(side,{**metadata,"rows":audits})
        write_json(a.output,display_numbers({**metadata,"execution_integrity":{"status":"complete" if complete else "running",
                  "common_ranked_pool":True,"checkpoint_resume_enabled":False},
                  "summary":summarize(rows,len(qs),policies),"results":rows,
                  "audit":{"details_file":side.name,"sha256":digest(side)}}))
    for q in qs:
        try:
            r,audit=run_one(q,archive[q["id"]],store,settings,policies)
            rows.append(r);audits.append(audit)
        except Exception as exc:
            rows.append({"id":q["id"],"question":q["question"],"category":q.get("category"),
                         "error":f"{type(exc).__name__}: {exc}"})
        print(f"{len(rows)}/{len(qs)} {q['id']} "+("error" if "error" in rows[-1] else "ok"),flush=True)
        checkpoint(False)
    checkpoint(True)
    print(json.dumps(display_numbers(summarize(rows,len(qs),policies)),ensure_ascii=False,indent=2))
    if len(audits)!=len(qs):
        raise SystemExit("Some paired cases failed; inspect errors in the report")

if __name__=="__main__":
    main()
