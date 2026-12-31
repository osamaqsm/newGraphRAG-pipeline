"""Paired answer and judge replay on the exact archived adaptive-SPARQL pool."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from app.config import Settings
from app.indexing.vector_store import index_identity
from app.knowledge_graph.preparation import prepare_graph
from app.llm.llm_provider import build_pipeline_llm
from app.pipeline import LegalGraphRAG
from app.retrieval.evidence_ranking import shortlist, select_evidence
from app.retrieval.source_ranking import reorder_candidates, ordering_metadata, ORDERINGS
from app.retrieval.query_planner import Plan
from evaluation.compare_evidence import load_comparison, rebuild_candidates
from evaluation.compare_traversal import CONFIG_KEYS, sha
from evaluation.provenance import validate_paths
from evaluation.reference_provider import ReferenceProvider
from evaluation import reference_judge
from evaluation.result_format import (compact_row, details_path, digest, display_numbers,
                                      mean, now, write_json)
from evaluation.run import score_sources

POLICIES = ("legacy", "compact")
SCHEMA = "legal-graphrag-controlled-answer-comparison.v1"
STAGES = ("candidate_at_5", "shortlist", "selected", "citations")
SCORES = ("recall", "precision", "mrr", "coverage")
ANSWER_SETTINGS = ("reranker_max_output_tokens", "generator_max_output_tokens",
                   "verifier_max_output_tokens", "answer_repair_enabled", "ollama_num_ctx")


class FrozenReplay(LegalGraphRAG):
    """Evaluation-only adapter: call production ask with one frozen ranked pool.

    No index, vector client, planner or traversal can be reached here. Gold is
    not an argument or attribute. Only shortlist and LLM evidence selection
    are performed in _retrieve; production ask performs all remaining stages.
    """
    def __init__(self, settings, store, llm, question, row, restored):
        super().__init__(settings, store, None, None, None, llm)
        self.question = question
        self.plan = Plan.model_validate(row["plan"])
        self.ranked, self.issues, self.trace, _ = restored
        self.frozen_sha = row["frozen_input_sha256"]

    def _retrieve(self, question, llm):
        if question != self.question:
            raise ValueError("Frozen question mismatch")
        ranked = reorder_candidates(self.ranked, self.issues, self.settings)
        limited, used = shortlist(ranked, self.settings, self.issues)
        selection = select_evidence(question, self.issues, limited, llm, self.settings)
        return self.plan, self.issues, ranked, limited, selection, self.trace["diagnostics"], used, None

    def close(self):
        # The outer experiment owns the shared provider; no index was opened.
        pass


def answer_one(question_id, question, row, restored, store, settings, llm):
    """No ground-truth data enters any of the production answer stages."""
    adapter = FrozenReplay(settings, store, llm, question, row, restored)
    start = time.perf_counter()
    result = adapter.ask(question, include_debug=True)
    elapsed = time.perf_counter() - start
    diag = result["retrieval"]["diagnostics"]
    diag.update(embedding_input_tokens=0, frozen_replay=True,
                frozen_input_sha256=row["frozen_input_sha256"],
                ranked_pool_sha256=restored[2]["ranked_digest"],
                issue_diagnostics_origin="archived adaptive SPARQL traversal (not new execution)")
    allowed = {c.evidence.id for c in restored[0]}
    actual = {x["evidence"]["id"] for x in result["retrieval"]["candidate_pool"]}
    if not actual <= allowed:
        raise ValueError(f"{question_id}: shortlist escaped the frozen pool")
    checks = validate_paths(store, result, settings.semantic_traversal_enabled)
    if any(v is False for v in checks.values()):
        raise ValueError(f"{question_id}: graph provenance verification failed")
    return result, elapsed, checks


def evaluate_one(q, result, elapsed, checks, gold, judge):
    # Ground truth is used only here, after the answer is complete.
    ret = result["retrieval"]
    ranked = [x["evidence"]["source_uri"] for x in ret["candidate_pool"]]
    selected = [x["evidence"]["source_uri"] for x in ret["selected"]]
    citations = [x["source_uri"] for x in result["citations"]]
    groups = q.get("required_source_groups", [])
    expected = q.get("expected_status", "answerable")
    r = {"id": q["id"], "question": q["question"], "category": q.get("category"),
         "expected_status": expected, "status": result["status"], "result": result,
         "latency_seconds": elapsed, "candidate_at_5": score_sources(groups, list(dict.fromkeys(ranked))[:5]),
         "shortlist": score_sources(groups, ranked), "selected": score_sources(groups, selected),
         "citations": score_sources(q.get("required_citation_groups", groups), citations),
         "llm_calls": ret["diagnostics"]["llm_calls"], "embedding_input_tokens": 0, **checks}
    start = time.perf_counter()
    try:
        r["judge"] = reference_judge.evaluate(q, result, gold, judge)
    except Exception as exc:
        r["judge_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
    r["judge_latency_seconds"] = time.perf_counter() - start
    return r


def is_judged(r):
    return "error" not in r and r.get("judge", {}).get("status") == "judged"


def method_summary(rows):
    ok = [r for r in rows if "error" not in r]
    j = reference_judge.summary(rows)
    by_type = defaultdict(list)
    for r in rows:
        by_type[r.get("category") or "unspecified"].append(r)
    return {
        "questions_completed": len(ok),
        "judged_questions": j["judged"],
        "questions_failed_to_run": len(rows) - len(ok),
        "needs_review": j["needs_review"],
        "end_to_end_success_rate": j["answer_accuracy"],
        "retrieval": {**{stage: {k: mean([r[stage][k] for r in ok]) for k in SCORES}
                          for stage in STAGES},
                      **{k: mean([r.get(k) for r in ok]) for k in
                         ("candidate_provenance_valid", "selected_provenance_valid", "graph_provenance_valid")}},
        "generation": {k: j[k] for k in reference_judge.METRICS},
        "denominators": j["denominators"],
        "mean_shortlist_evidence_count": mean([len(r["result"]["retrieval"]["candidate_pool"]) for r in ok]),
        "mean_shortlist_tokens": mean([r["result"]["retrieval"]["shortlist_tokens"] for r in ok]),
        "mean_latency_seconds": mean([r["latency_seconds"] for r in ok]),
        "mean_judge_latency_seconds": mean([r["judge_latency_seconds"] for r in ok]),
        "mean_tokens": {**{k: mean([sum(c.get(k, 0) or 0 for c in r["llm_calls"]) for r in ok])
                          for k in ("input_tokens", "output_tokens")},
                        "embedding_input_tokens": 0},
        "by_test_type": {k: {"count": len(rs),
                            "end_to_end_success_rate": reference_judge.summary(rs)["answer_accuracy"],
                            "shortlist_recall": mean([r.get("shortlist", {}).get("recall") for r in rs])}
                         for k, rs in by_type.items()}}


def summarize(rows, requested, policies=POLICIES):
    baseline, challenger = policies
    paired = [r for r in rows if all(is_judged(r["methods"].get(p, {})) for p in policies)]
    matched = {p: method_summary([r["methods"][p] for r in paired]) for p in policies}
    # Report all executed results separately; an unjudged/error cannot become a success.
    all_methods = {p: method_summary([r["methods"][p] for r in rows if p in r["methods"]])
                   for p in policies}
    counts = {"both_correct": 0, "both_incorrect": 0, f"{challenger}_only_correct": 0, f"{baseline}_only_correct": 0}
    for r in paired:
        a, b = (r["methods"][p]["judge"]["answer_accuracy"] is True for p in policies)
        key = ("both_correct" if a and b else "both_incorrect" if not a and not b
               else f"{challenger}_only_correct" if b else f"{baseline}_only_correct")
        counts[key] += 1
    def delta(path):
        a, b = matched[baseline], matched[challenger]
        for key in path:
            a, b = a[key], b[key]
        return b-a if a is not None and b is not None else None
    return {"questions_requested": requested,
            "questions_processed": len(rows),
            "complete_judged_pairs": len(paired),
            "excluded_or_failed_pairs": len(rows)-len(paired),
            "matched_pair_metrics": matched,
            **({"all_processed_method_metrics": all_methods} if len(paired) != len(rows) else {}),
            "paired_outcomes": counts,
            f"{challenger}_minus_{baseline}": {
                "end_to_end_success_rate": delta(("end_to_end_success_rate",)),
                "shortlist_recall": delta(("retrieval", "shortlist", "recall")),
                "selected_recall": delta(("retrieval", "selected", "recall")),
                **{k: delta(("generation", k)) for k in ("correctness", "completeness", "faithfulness")}}}


def budget_overrides_requested(args):
    return any(getattr(args,k,None) is not None for k in
               ("baseline_budget","baseline_cap","challenger_budget","challenger_cap"))


def ordering_overrides_requested(args):
    return any(getattr(args, k, None) is not None for k in ("baseline_ordering", "challenger_ordering"))


def comparison_arms(args, settings):
    explicit=budget_overrides_requested(args)
    arms={}
    for side in ("baseline","challenger"):
        policy=getattr(args,side+"_policy")
        b=getattr(args,side+"_budget",None)
        k=getattr(args,side+"_cap",None)
        budget=settings.evidence_context_budget if b is None else b
        cap=settings.evidence_candidates if k is None else k
        if budget<1000 or cap<1:
            raise ValueError("Evidence budget must be >=1000 and cap positive")
        ordering=getattr(args,side+"_ordering",None) or "original"
        if ordering!="original" and policy!="compact":
            raise ValueError("Source ordering requires compact packing")
        key=f"{policy}_b{budget}_k{cap}" if explicit else policy
        if ordering_overrides_requested(args):key+=f"_{ordering}"
        if key in arms:
            raise ValueError("Choose two distinct policy/budget/cap/ordering configurations")
        arms[key]={"evidence_policy":policy,"evidence_context_budget":budget,"evidence_candidates":cap,"evidence_ordering":ordering}
    return arms


def preflight(args):
    compact, raw = load_comparison(args.replay)
    bdata = json.loads(args.benchmark.read_bytes())
    bh = digest(args.benchmark)
    if raw["benchmark"]["sha256"] != bh:
        raise ValueError("Benchmark SHA mismatch")
    qs = bdata["questions"] if isinstance(bdata, dict) else bdata
    if isinstance(bdata, dict) and bdata.get("article_source_map") is not None:
        raise ValueError("Source-group benchmark required")
    gold, rubric_meta = reference_judge.load_rubric(args.reference_rubric, args.benchmark)
    if args.question_id:
        ids = set(args.question_id)
        qs = [q for q in qs if q["id"] in ids]
        if {q["id"] for q in qs} != ids:
            raise ValueError("Unknown question ID")
    if args.limit is not None:
        qs = qs[:args.limit]
    if not qs:
        raise ValueError("No questions selected")
    archive = {r["id"]: r for r in raw["rows"]}
    report = {r["id"]: r for r in compact["results"]}
    if len(archive) != len(raw["rows"]) or len(report) != len(compact["results"]) or len({q["id"] for q in qs}) != len(qs):
        raise ValueError("Duplicate archived or benchmark IDs")
    overrides = {k: getattr(args, k) for k in ("pipeline_llm_provider", "pipeline_llm_model") if getattr(args, k) is not None}
    # Validate/rebuild at the archived original settings. Only after that
    # do explicit experimental budget/cap overrides enter each answer arm.
    if budget_overrides_requested(args) or ordering_overrides_requested(args):
        overrides.update({k:raw["frozen_comparison_settings"][k] for k in
                          ("evidence_context_budget","evidence_candidates")})
    settings = Settings(legal_mode=True, evidence_ranking_mode="graph_only",
                        semantic_traversal_enabled=True, paired_semantic_ablation=False,
                        traversal_backend="sparql", evidence_policy="legacy",evidence_ordering="original", **overrides)
    arms=comparison_arms(args,settings)
    mismatch = [k for k in CONFIG_KEYS if raw["frozen_comparison_settings"].get(k) != getattr(settings, k)]
    if mismatch:
        raise ValueError("Archived settings differ: " + ", ".join(mismatch))
    if raw["embedding_model"] != settings.openai_embedding_model:
        raise ValueError("Archived embedding identity differs")
    store, validation, _ = prepare_graph(settings)
    if not validation["usable"] or store.profile.fingerprint != raw["dataset_fingerprint"]:
        raise ValueError("Unusable KG or KG fingerprint mismatch")
    if isinstance(bdata, dict) and bdata.get("expected_kg_fingerprint") not in (None, store.profile.fingerprint):
        raise ValueError("Benchmark KG fingerprint mismatch")
    if index_identity(store, settings, settings.openai_embedding_model) != raw["index_id"]:
        raise ValueError("Prepared profile/text-window/tokenizer identity mismatch")

    print("Preflight: validating all frozen paths and shortlist budgets before model calls...", flush=True)
    prepared = {}
    for q in qs:
        i = q["id"]
        if i not in archive or i not in report or "C_adaptive_sparql" not in archive[i].get("methods", {}):
            raise ValueError("Missing completed adaptive SPARQL result: " + i)
        if report[i]["question"] != q["question"] or report[i]["frozen_input_sha256"] != archive[i]["frozen_input_sha256"]:
            raise ValueError("Question or frozen input mismatch: " + i)
        restored = rebuild_candidates(archive[i], store, settings)
        prepared[i] = restored
    metadata = {
        "schema_version": SCHEMA, "created_at_utc": now(),
        "mode": "graph_constrained_comparison" if any(c["evidence_ordering"]=="source_hybrid" for c in arms.values()) else "graph_only",
        "traversal_backend": "sparql", "frontier_policy": "adaptive",
        "benchmark": {**compact["benchmark"], "path": str(args.benchmark), "frozen": True},
        "dataset_fingerprint": store.profile.fingerprint, "index_id": raw["index_id"],
        "pipeline_models": {
            **{stage: {"provider": settings.pipeline_llm_provider, "model": settings.pipeline_llm_model}
               for stage in ("evidence_selector", "answer_generator", "citation_verifier", "answer_repair")},
            "judge": {"provider": "openai", "model": args.judge_model}},
        "frozen_comparison_settings": {**raw["frozen_comparison_settings"],
            **{k: getattr(settings, k) for k in ANSWER_SETTINGS},
            "reference_rubric": rubric_meta, "judge_prompt_sha256": sha(reference_judge.PROMPT)},
        "replay": {"path": str(args.replay), "sha256": digest(args.replay),
                   "audit_sha256": compact["audit"]["sha256"],
                   "ranked_pool": "exact archived adaptive SPARQL ranked evidence",
                   "query_planner_calls": 0, "concept_linking_calls": 0, "embedding_calls": 0,
                   "sparql_calls": 0, "index_calls": 0},
        "methods": {label:{"legacy":"original shortlist and per-item metadata",
                          "compact":"compact packing with "+cfg["evidence_ordering"]+" ordering",
                          "coverage":"greedy graph coverage and shared metadata",
                          "path_coverage":"compact baseline, protected anchors and graph-path exchanges"}[cfg["evidence_policy"]]
                    for label,cfg in arms.items()},
        "arm_ordering":{label:ordering_metadata(cfg["evidence_ordering"]) for label,cfg in arms.items()},
        "arm_settings":arms,
        "selected_question_ids": [q["id"] for q in qs]}
    return settings, store, qs, gold, archive, prepared, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "replay", "reference-rubric", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-provider", choices=["openai"], default="openai")
    parser.add_argument("--pipeline-provider", dest="pipeline_llm_provider")
    parser.add_argument("--pipeline-model", dest="pipeline_llm_model")
    parser.add_argument("--baseline-policy",choices=["legacy","compact","coverage","path_coverage"],default="legacy")
    parser.add_argument("--challenger-policy",choices=["legacy","compact","coverage","path_coverage"],default="compact")
    for side in ("baseline","challenger"):
        parser.add_argument("--"+side+"-budget",type=int,help="Evidence fragment token budget (default: archived)")
        parser.add_argument("--"+side+"-cap",type=int,help="Maximum evidence units (default: archived)")
        parser.add_argument("--"+side+"-ordering",choices=ORDERINGS,help="Ordering of the exact graph-reached pool (default: original)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-id", action="append")
    args = parser.parse_args()
    if not (budget_overrides_requested(args) or ordering_overrides_requested(args)) and args.baseline_policy==args.challenger_policy:
        parser.error("Choose different policies or explicit budget/cap/ordering overrides")
    if args.limit is not None and args.limit < 1:
        parser.error("Positive --limit required")
    side = details_path(args.output)
    if args.output.exists() or side.exists() or any(p.resolve() in {args.benchmark.resolve(), args.replay.resolve(), args.reference_rubric.resolve()} for p in (side, args.output)):
        parser.error("Choose unused output and sidecar names")
    settings, store, qs, gold, archive, prepared, meta = preflight(args)
    policies=tuple(meta["arm_settings"])
    rows = []
    def checkpoint(complete):
        report = []
        qmap = {q["id"]:q for q in qs}
        for pair in rows:
            q = qmap[pair["id"]]
            methods = {}
            for p, r in pair["methods"].items():
                methods[p] = compact_row(r, q)
                methods[p]["judge_latency_seconds"] = r.get("judge_latency_seconds")
                if r.get("judge", {}).get("status") == "needs_review":
                    methods[p]["judge_error"] = r["judge"].get("review", {}).get("error")
            report.append({**{k:v for k,v in pair.items() if k != "methods"}, "methods":methods})
        integrity = {"status":"complete" if complete else "running",
                     "common_ranked_pool":True, "checkpoint_resume_enabled":False,
                     "latency_excludes_archived_retrieval":True,
                     "llm_outputs_are_not_deterministic":True}
        summary = summarize(rows, len(qs), policies)
        write_json(side, {**meta, "execution_integrity":integrity, "summary":summary, "rows":rows})
        write_json(args.output, display_numbers({**meta, "execution_integrity":integrity,
                    "summary":summary, "results":report, "audit":{"details_file":side.name, "sha256":digest(side)}}))
    llm = build_pipeline_llm(settings)
    judge = None
    try:
        judge = ReferenceProvider(settings, "openai", args.judge_model)
        for n, q in enumerate(qs, 1):
            i = q["id"]
            restored = prepared[i]
            frozen = archive[i]
            # Alternate the order; both arms use the same provider configuration.
            order = policies if n % 2 else policies[::-1]
            pair = {"id":i, "question":q["question"], "category":q.get("category"),
                    "frozen_input_sha256":frozen["frozen_input_sha256"],
                    "ranked_pool_sha256":restored[2]["ranked_digest"],
                    "ranked_evidence_count":len(restored[0]), "execution_order":list(order), "methods":{}}
            rows.append(pair)
            for p in order:
                config = settings.model_copy(update=meta["arm_settings"][p])
                try:
                    result, elapsed, checks = answer_one(i, q["question"], frozen, restored, store, config, llm)
                    r = evaluate_one(q, result, elapsed, checks, gold[i], judge)
                except Exception as exc:
                    r = {"id":i, "question":q["question"], "category":q.get("category"),
                         "expected_status":q.get("expected_status","answerable"),
                         "error":f"{type(exc).__name__}: {str(exc)[:500]}"}
                pair["methods"][p] = r
                print(f"{n}/{len(qs)} {i} {p}: " + ("judged" if is_judged(r) else "error/review"), flush=True)
                checkpoint(False)
        checkpoint(True)
        print(json.dumps(display_numbers(summarize(rows, len(qs), policies)), ensure_ascii=False, indent=2))
        if summarize(rows,len(qs),policies)["complete_judged_pairs"] != len(qs):
            raise SystemExit("Some pairs failed or need review; inspect report and audit.")
    finally:
        try:
            if judge is not None: judge.close()
        finally:
            if hasattr(llm, "close"): llm.close()


if __name__ == "__main__":
    main()
