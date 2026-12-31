"""Matched evidence-ordering experiment with fixed adaptive-SPARQL candidates.

Original, source_graph, source_hybrid; no fresh query, graph, embedding, index,
LLM or judge. All arms use the original Compact budget and exact same candidates.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from app.config import Settings
from app.indexing.vector_store import index_identity
from app.knowledge_graph.preparation import prepare_graph
from app.retrieval.evidence_ranking import shortlist
from app.retrieval.evidence_packing import pack_evidence
from app.retrieval.source_ranking import ORDERINGS, ordering_metadata, reorder_candidates
from evaluation.compare_evidence import load_comparison, rebuild_candidates
from evaluation.compare_evidence_budgets import (SCHEMA as BUDGET_SCHEMA, arm_name,
    measure, verify_previous, SCORES)
from evaluation.compare_traversal import CONFIG_KEYS, sha
from evaluation.result_format import details_path, digest, display_numbers, mean, now, write_json
from evaluation.run import score_sources

SCHEMA = "legal-graphrag-evidence-ranking-comparison.v1"
STAGES = ("ranked_source_at_5", "candidate_at_5", "shortlist")


def run_one(q, frozen, store, settings, reference=None):
    candidates, issues, trace, valid = rebuild_candidates(frozen, store, settings)
    original_ids = [c.evidence.id for c in candidates]
    original_pos = {eid:i for i,eid in enumerate(original_ids,1)}
    evidence_by_id = {c.evidence.id:c for c in candidates}
    # Rank and pack all arms before scoring. No gold or expected sources in
    # either ordering function or packer, including the local BM25 corpus.
    selections = {}
    audits = {}
    for method in ORDERINGS:
        cfg = settings.model_copy(update={"evidence_policy":"compact","evidence_ordering":method})
        explanation = {}
        t = time.perf_counter()
        ranked = reorder_candidates(candidates, issues, cfg, explanation)
        rank_time = time.perf_counter()-t
        ids = [c.evidence.id for c in ranked]
        if len(ids)!=len(original_ids) or set(ids)!=set(original_ids) or any(
                evidence_by_id[c.evidence.id] is not c for c in ranked):
            raise ValueError("Ordering changed frozen candidate identity")
        t = time.perf_counter()
        limited, used = shortlist(ranked, cfg, issues)
        pack_time = time.perf_counter()-t
        selections[method] = (ranked,limited,used,cfg,rank_time,pack_time)
        audits[method] = {**explanation,
            "ranked_evidence_ids":ids,
            "shortlist":[{"alias":a,"id":c.evidence.id,"source_uri":c.evidence.source_uri,
                          "original_rank":original_pos[c.evidence.id]} for a,c,_ in limited],
            "packed_fragment_sha256":sha(pack_evidence([p for _,_,p in limited],"candidates",cfg))}
    outcomes = {}
    for method,(ranked,limited,used,cfg,rt,pt) in selections.items():
        scored = measure(q,ranked,limited,used,cfg)
        scored["ranked_source_at_5"] = score_sources(q.get("required_source_groups",[]),
                list(dict.fromkeys(c.evidence.source_uri for c in ranked))[:5])
        scored.update(candidate_provenance_valid=valid, ranking_latency_seconds=rt,
                     packing_latency_seconds=pt)
        outcomes[method] = scored
    if reference is not None:
        # Reference is the prior budget experiment's exact baseline, not just
        # an aggregate recall. Verify IDs and order as well as earlier metrics.
        ref=reference["arms"][arm_name(settings.evidence_context_budget,settings.evidence_candidates)]
        verify_previous(q,outcomes["original"],{**reference,"methods":{"compact":ref}},frozen,trace)
        if outcomes["original"]["shortlisted_evidence_ids"]!=ref["shortlisted_evidence_ids"]:
            raise ValueError("Original order does not reproduce budget-reference evidence IDs")
    base=outcomes["original"]
    for method, row in outcomes.items():
        if row["reached"]["recall"]!=base["reached"]["recall"] or row["reached"]["coverage"]!=base["reached"]["coverage"]:
            raise ValueError("Reached pool changed")
        row["groups_recovered"] = sorted(set(base["missing_shortlist_groups"])-set(row["missing_shortlist_groups"]))
        row["groups_lost"] = sorted(set(row["missing_shortlist_groups"])-set(base["missing_shortlist_groups"]))
    meta={"id":q["id"],"question":q["question"],"category":q.get("category"),
          "expected_status":q.get("expected_status","answerable"),
          "required_source_groups":q.get("required_source_groups",[]),
          "frozen_input_sha256":frozen["frozen_input_sha256"],"ranked_pool_sha256":trace["ranked_digest"],
          "ranked_evidence_count":len(candidates),"baseline_verified_against_budget_reference":reference is not None}
    return {**meta,"methods":outcomes}, {**meta,"methods":audits}


def summarize(rows, requested):
    complete=[r for r in rows if "error" not in r]
    answerable=[r for r in complete if r["required_source_groups"]]
    stats={}
    for method in ORDERINGS:
        vals=[r["methods"][method] for r in complete]
        pairs=[(r["methods"]["original"],r["methods"][method]) for r in answerable]
        delta=[new["shortlist"]["recall"]-old["shortlist"]["recall"] for old,new in pairs]
        stats[method]={
            **{stage:{key:mean([v[stage][key] for v in vals]) for key in SCORES} for stage in STAGES},
            "mean_shortlist_tokens":mean([v["shortlist_tokens"] for v in vals]),
            "mean_shortlist_evidence_count":mean([v["shortlist_evidence_count"] for v in vals]),
            "mean_shortlist_source_count":mean([v["shortlist_source_count"] for v in vals]),
            "mean_ranking_latency_seconds":mean([v["ranking_latency_seconds"] for v in vals]),
            "mean_packing_latency_seconds":mean([v["packing_latency_seconds"] for v in vals]),
            "candidate_provenance_valid":mean([v["candidate_provenance_valid"] for v in vals]),
            "missing_source_groups":sum(len(v["missing_shortlist_groups"]) for v in vals),
            "missing_group_reasons":dict(Counter(g["status"] for v in vals for g in v["group_diagnostics"] if g["status"]!="covered")),
            "vs_original":{"recall_delta":mean(delta),
                "questions_improved":sum(x>1e-12 for x in delta),
                "questions_regressed":sum(x< -1e-12 for x in delta),
                "questions_unchanged":sum(abs(x)<=1e-12 for x in delta),
                "groups_recovered":sum(len(v["groups_recovered"]) for v in vals),
                "groups_lost":sum(len(v["groups_lost"]) for v in vals)}}
    by_category=defaultdict(list)
    for r in complete:by_category[r.get("category") or "unspecified"].append(r)
    return {"questions_requested":requested,"questions_processed":len(rows),
            "complete_matched_questions":len(complete),"failed_questions":len(rows)-len(complete),
            "answerable_matched_questions":len(answerable),
            "reached":{"recall":mean([r["methods"]["original"]["reached"]["recall"] for r in complete]),
                "coverage":mean([r["methods"]["original"]["reached"]["coverage"] for r in complete]),
                "required_source_groups":sum(len(r["required_source_groups"]) for r in complete),
                "groups_not_reached":sum(g["status"]=="not_reached" for r in complete
                    for g in r["methods"]["original"]["group_diagnostics"])},
            "methods":stats,"by_test_type":{name:{"count":len(rs),**{
                m:{"shortlist_recall":mean([r["methods"][m]["shortlist"]["recall"] for r in rs]),
                   "shortlist_precision":mean([r["methods"][m]["shortlist"]["precision"] for r in rs])}
                for m in ORDERINGS}} for name,rs in by_category.items()}}


def load_budget_reference(path, replay, compact, raw, benchmark_sha):
    data=json.loads(path.read_bytes())
    if data.get("schema_version")!=BUDGET_SCHEMA or data.get("execution_integrity",{}).get("status")!="complete":
        raise ValueError("Expected completed evidence-budget comparison")
    for key in ("dataset_fingerprint","index_id","frozen_comparison_settings"):
        if data.get(key)!=raw.get(key):
            raise ValueError("Budget reference differs: "+key)
    if (data["benchmark"]["sha256"]!=benchmark_sha or data["replay"]["sha256"]!=digest(replay)
            or data["replay"]["audit_sha256"]!=compact["audit"]["sha256"]):
        raise ValueError("Budget reference replay/benchmark identity differs")
    b=raw["frozen_comparison_settings"]["evidence_context_budget"]
    k=raw["frozen_comparison_settings"]["evidence_candidates"]
    if data["comparison_grid"]["baseline_arm"]!=arm_name(b,k):
        raise ValueError("Budget reference baseline differs")
    rows={r["id"]:r for r in data["results"]}
    if len(rows)!=len(data["results"]):
        raise ValueError("Duplicate budget reference IDs")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark","replay","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--reference",type=Path,help="Completed budget sensitivity report; verify exact baseline")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--question-id",action="append")
    a=parser.parse_args()
    if a.limit is not None and a.limit<1:parser.error("Positive limit required")
    side=details_path(a.output)
    inputs={a.benchmark.resolve(),a.replay.resolve()}
    if a.reference:inputs.add(a.reference.resolve())
    if a.output.exists() or side.exists() or any(p.resolve() in inputs for p in (a.output,side)):
        parser.error("Choose unused report and sidecar")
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
    if not qs:parser.error("No selected questions")
    archive={r["id"]:r for r in raw["rows"]}
    report={r["id"]:r for r in compact["results"]}
    if len(archive)!=len(raw["rows"]) or len(report)!=len(compact["results"]) or len({q["id"] for q in qs})!=len(qs):
        parser.error("Duplicate question IDs")
    refs=load_budget_reference(a.reference,a.replay,compact,raw,bh) if a.reference else {}
    for q in qs:
        i=q["id"]
        if i not in archive or i not in report or "C_adaptive_sparql" not in archive[i].get("methods",{}):
            parser.error("Missing adaptive pool: "+i)
        if report[i]["question"]!=q["question"] or report[i]["frozen_input_sha256"]!=archive[i]["frozen_input_sha256"]:
            parser.error("Frozen question differs: "+i)
        if a.reference and (i not in refs or "error" in refs[i]):parser.error("Missing baseline reference: "+i)
    cfg=raw["frozen_comparison_settings"]
    settings=Settings(legal_mode=True,evidence_ranking_mode="graph_only",semantic_traversal_enabled=True,
        paired_semantic_ablation=False,traversal_backend="sparql",evidence_policy="legacy",evidence_ordering="original",
        evidence_context_budget=cfg["evidence_context_budget"],evidence_candidates=cfg["evidence_candidates"])
    mismatch=[k for k in CONFIG_KEYS if cfg.get(k)!=getattr(settings,k)]
    if mismatch:parser.error("Archived settings differ: "+", ".join(mismatch))
    if raw["embedding_model"]!=settings.openai_embedding_model:parser.error("Embedding model identity differs")
    store,validation,_=prepare_graph(settings)
    if not validation["usable"] or store.profile.fingerprint!=raw["dataset_fingerprint"]:
        parser.error("KG usability/fingerprint differs")
    if isinstance(bench,dict) and bench.get("expected_kg_fingerprint") not in (None,store.profile.fingerprint):
        parser.error("Benchmark KG differs")
    if index_identity(store,settings,settings.openai_embedding_model)!=raw["index_id"]:
        parser.error("Prepared profile/text-window/tokenizer identity differs")
    meta={"schema_version":SCHEMA,"created_at_utc":now(),"mode":"graph_constrained_comparison",
          "source_discovery_mode":"graph_only","traversal_backend":"sparql","frontier_policy":"adaptive",
          "evidence_policy":"compact","benchmark":compact["benchmark"],"dataset_fingerprint":store.profile.fingerprint,
          "index_id":raw["index_id"],"frozen_comparison_settings":cfg,
          "methods":{m:ordering_metadata(m) for m in ORDERINGS},
          "replay":{"path":str(a.replay),"sha256":digest(a.replay),"audit_sha256":compact["audit"]["sha256"],
              "reference_path":str(a.reference) if a.reference else None,
              "reference_sha256":digest(a.reference) if a.reference else None,
              "llm_calls":0,"embedding_calls":0,"sparql_calls":0,"index_calls":0}}
    rows=[];audits=[]
    def checkpoint(complete):
        write_json(side,{**meta,"rows":audits})
        write_json(a.output,display_numbers({**meta,
            "execution_integrity":{"status":"complete" if complete else "running","common_ranked_pool":True,
                "only_ordering_varies":True,"budget_reference_requested":bool(a.reference),"checkpoint_resume_enabled":False},
            "summary":summarize(rows,len(qs)),"results":rows,
            "audit":{"details_file":side.name,"sha256":digest(side)}}))
    for q in qs:
        try:
            row,audit=run_one(q,archive[q["id"]],store,settings,refs.get(q["id"]))
            rows.append(row);audits.append(audit)
        except Exception as exc:
            rows.append({"id":q["id"],"question":q["question"],"error":f"{type(exc).__name__}: {exc}"})
        print(f"{len(rows)}/{len(qs)} {q['id']} "+("error" if "error" in rows[-1] else "ok"),flush=True)
        checkpoint(False)
    checkpoint(True)
    print(json.dumps(display_numbers(summarize(rows,len(qs))),ensure_ascii=False,indent=2))
    if len(audits)!=len(qs):raise SystemExit("Some matched ranking cases failed; inspect report.")

if __name__=="__main__":
    main()
