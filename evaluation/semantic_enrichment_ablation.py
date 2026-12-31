"""Paired, concept-index-only SKOS alternative-label ablation.

Both arms call the unmodified production QA pipeline on the same GraphStore.
The only experimental treatment is the searchable concept representation.
"""
import argparse
from copy import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from contextvars import ContextVar
from types import SimpleNamespace

from rdflib import Graph, Literal, SKOS
from app.config import Settings
from app.indexing.representation import stable_id
from app.indexing.vector_store import (
    MemoryConceptIndex, WeaviateConceptIndex, OpenAIEmbedder, load_vectors,
    save_vectors,
)
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.rdf_loader import ident
from app.knowledge_graph.preparation import prepare_graph, open_index
from app.pipeline import LegalGraphRAG, TrackedLLM
from app.retrieval.query_planner import plan_question
from evaluation.run import score_sources
from evaluation.fact_judge import judge_answer, judge_summary, JUDGE_VERSION
from evaluation.provenance import validate_paths

ARMS = ("with_alternative_labels", "without_alternative_labels")
VERSION = "concept-alt-label-ablation-v1"


def concept_index_view(store):
    """Build descriptors from a temporary RDF copy without semantic SKOS altLabels.

    Removing assertions in the temporary copy also prevents aliases chosen as
    display names from re-entering descriptors via neighbouring relations.
    Only descriptors from that copy are used; all runtime nodes, edges, texts,
    ontology profile, and traversal data remain the original objects.
    """
    semantic = set(store.descriptors)
    remove = {
        (s, p, o) for s, p, o in store.rdf.triples((None, SKOS.altLabel, None))
        if ident(s) in semantic and isinstance(o, Literal)
    }
    if not remove:
        raise ValueError("No SKOS altLabel literals on semantic entities; ablation has no treatment.")
    graph = Graph()
    for triple in store.rdf:
        if triple not in remove:
            graph.add(triple)
    temporary = GraphStore(graph, store.profile, store.settings)
    if set(temporary.descriptors) != semantic:
        raise ValueError("Removing alternative labels changed concept membership; cannot isolate index.")
    if set(temporary.edges) != set(store.edges) or temporary.evidence != store.evidence:
        raise ValueError("Temporary descriptor construction changed edges or evidence; stopped.")
    changed = [u for u in sorted(semantic) if temporary.descriptors[u] != store.descriptors[u]]
    if not changed:
        raise ValueError("Alternative labels do not change any indexed descriptors.")
    view = copy(store)
    view.descriptors = dict(temporary.descriptors)
    return view, {
        "semantic_concepts": len(semantic),
        "concepts_with_alternative_labels": len({s for s, _, _ in remove}),
        "removed_alternative_label_assertions": len(remove),
        "changed_descriptors": len(changed),
        "unchanged_descriptors": len(semantic) - len(changed),
        "changed_concept_uris": changed,
        "scope": "semantic SKOS altLabel literals in concept index only",
    }


def ablated_index_id(base_id, view):
    return stable_id(VERSION, base_id, sorted(view.descriptors.items()))


def ablated_vectors(store, view, base_vectors, embedder, path, identity):
    """Only re-embed changed concept texts; all other vectors are bit-identical."""
    changed = {"concept:" + u: t for u, t in view.descriptors.items()
               if t != store.descriptors[u]}
    if path.exists():
        out = load_vectors(path, view, identity)
        if any(out[k] != v for k, v in base_vectors.items() if k not in changed):
            raise ValueError("Ablation cache changed control vectors; use a fresh experiment artifact directory.")
        return out, True, 0
    out = dict(base_vectors)
    unique = list(dict.fromkeys(changed.values()))
    values = embedder.embed(unique)
    dim = len(next(iter(base_vectors.values())))
    if len(values) != len(unique) or any(
        len(v) != dim or any(not math.isfinite(x) for x in v) for v in values
    ):
        raise ValueError("Invalid ablation embeddings.")
    lookup = dict(zip(unique, values))
    out.update({k: lookup[t] for k, t in changed.items()})
    save_vectors(path, identity, out)
    return out, False, len(unique)


class SharedQueryInputs:
    """One genuine planner and embedding call per question, replayed in both arms."""
    def __init__(self, question, store, settings, llm, embedder):
        tracked = TrackedLLM(llm)
        self.question = question
        self.plan = plan_question(question, store.profile, tracked, settings)
        self.texts = ["\n".join([v.issue, v.semantic_query, *v.provided_facts, *v.constraints])
                      for v in self.plan.atomic_issues]
        self.vectors = embedder.embed(self.texts)
        if len(self.vectors) != len(self.texts):
            raise ValueError("Shared query embedding count mismatch.")
        self.meta = {
            "plan": self.plan.model_dump(),
            "plan_sha256": stable_id(self.plan.model_dump()),
            "query_vectors_sha256": stable_id(self.vectors),
            "planner_calls": tracked.calls,
            "embedding_input_tokens": (embedder.request_tokens.get()
                                       if hasattr(embedder, "request_tokens") else None),
        }


class ReplayPlanner:
    def __init__(self, shared, delegate):
        self.shared, self.delegate = shared, delegate

    def generate_structured(self, **kwargs):
        if kwargs["schema_name"] == "adaptive_legal_query":
            if kwargs["payload"]["question"] != self.shared.question:
                raise ValueError("Replay planner received another question.")
            return SimpleNamespace(data=self.shared.plan.model_dump(),
                                   usage=SimpleNamespace(input_tokens=0, output_tokens=0))
        return self.delegate.generate_structured(**kwargs)


class ReplayQueryEmbedder:
    def __init__(self, shared):
        self.shared = shared
        self.request_tokens = ContextVar("shared_query_tokens", default=0)

    def embed(self, texts):
        if list(texts) != self.shared.texts:
            raise ValueError("Pipeline query construction changed; cannot replay embeddings safely.")
        return self.shared.vectors


def anchor_scores(store, gold, issues):
    scores = {}
    for k in (1, 3, 5, 12):
        uris = []
        for issue in issues.values():
            for u in list(issue["seed_scores"])[:k]:
                uris.extend(source_uri for source_uri, _ in store.anchors[u])
        scores[str(k)] = score_sources(gold, uris)
    return scores


def score_arm(q, result, store, judge):
    gold = q.get("required_source_groups", [])
    ret = result["retrieval"]
    ranked = [v["evidence"]["source_uri"] for v in ret["candidate_pool"]]
    selected = [v["evidence"]["source_uri"] for v in ret["selected"]]
    citations = [v["source_uri"] for v in result["citations"]]
    row = {
        "id": q["id"], "status": result["status"],
        "candidate_at_5": score_sources(gold, list(dict.fromkeys(ranked))[:5]),
        "shortlist": score_sources(gold, ranked),
        "selected": score_sources(gold, selected),
        "citations": score_sources(q.get("required_citation_groups", gold), citations),
        "seed_anchor_at_k": anchor_scores(store, gold, ret["diagnostics"]["issues"]),
        "abstention_correct": (result["status"] == "insufficient_evidence") ==
                              (q.get("expected_status", "answerable") == "unanswerable"),
        "result": result,
    }
    row.update(validate_paths(store, result, True))
    try:
        row["judge"] = judge_answer(q, result, judge)
    except Exception as e:
        row["judge_error"] = f"{type(e).__name__}: {e}"
    return row


def run_pair(q, store, settings, indices, base_vectors, llm, embedder, judge, order=ARMS):
    """Same graph, same plan, same query embedding and config; separate QA calls."""
    pair = {"id": q["id"], "question": q["question"],
            "expected_status": q.get("expected_status", "answerable"), "order": list(order), "arms": {}}
    try:
        shared = SharedQueryInputs(q["question"], store, settings, llm, embedder)
        pair["shared"] = shared.meta
    except Exception as e:
        pair["shared_error"] = f"{type(e).__name__}: {e}"
        for arm in ARMS:
            pair["arms"][arm] = {"error": pair["shared_error"]}
        return pair
    for arm in order:
        t = time.perf_counter()
        try:
            # Keep the graph and all traversal vectors literally identical.
            model = LegalGraphRAG(settings, store, indices[arm], base_vectors,
                                  ReplayQueryEmbedder(shared), ReplayPlanner(shared, llm))
            result = model.ask(q["question"], include_debug=True)
            if result["retrieval"]["plan"] != shared.meta["plan"]:
                raise ValueError("Paired run did not use the frozen query plan.")
            row = score_arm(q, result, store, judge)
            row["latency_seconds_excluding_shared_and_including_judge"] = time.perf_counter() - t
            pair["arms"][arm] = row
        except Exception as e:
            pair["arms"][arm] = {"error": f"{type(e).__name__}: {e}"}
    if all("error" not in pair["arms"][a] for a in ARMS):
        left, right = [pair["arms"][a]["result"]["retrieval"]["diagnostics"]["issues"] for a in ARMS]
        if set(left) != set(right):
            raise ValueError("Paired issue IDs differ.")
        pair["linking_changes"] = {
            "atomic_issues": len(left),
            "bm25_top_candidates_membership_changed": sum(
                set(left[i]["bm25_candidates"]) != set(right[i]["bm25_candidates"]) for i in left),
            "vector_top_candidates_membership_changed": sum(
                set(left[i]["vector_candidates"]) != set(right[i]["vector_candidates"]) for i in left),
            "seed_membership_changed": sum(
                set(left[i]["seed_scores"]) != set(right[i]["seed_scores"]) for i in left),
            "seed_order_changed": sum(
                list(left[i]["seed_scores"]) != list(right[i]["seed_scores"]) for i in left),
        }
    return pair


def mean(values):
    return statistics.mean(values) if values else None


def summarize(pairs):
    complete = [p for p in pairs if all("error" not in p["arms"][a] for a in ARMS)]
    answerable = [p for p in complete if p["expected_status"] == "answerable"]
    out = {"attempted_pairs": len(pairs), "completed_qa_pairs": len(complete),
           "completed_answerable_qa_pairs": len(answerable),
           "both_judges_completed": sum(all(p["arms"][a].get("judge", {}).get("judge_valid", False) for a in ARMS) for p in complete),
           "per_arm": {}, "paired_deltas_with_minus_without": {}}
    for arm in ARMS:
        rows = [{**p["arms"][arm], "expected_status": p["expected_status"]} for p in pairs]
        paired = [p["arms"][arm] for p in answerable]
        ok = [r for r in rows if "error" not in r]
        s = {"completed": len(ok), "errors": len(rows) - len(ok), **judge_summary(rows)}
        for stage in ("candidate_at_5", "shortlist", "selected", "citations"):
            for metric in ("recall", "precision", "mrr", "coverage"):
                s[f"{stage}_{metric}"] = mean([r[stage][metric] for r in paired
                                                 if r[stage][metric] is not None])
        for k in ("1", "3", "5", "12"):
            s[f"seed_anchor_recall_at_{k}"] = mean([r["seed_anchor_at_k"][k]["recall"] for r in paired
                                                   if r["seed_anchor_at_k"][k]["recall"] is not None])
        for flag in ("candidate_provenance_valid", "selected_provenance_valid", "graph_provenance_valid"):
            s[flag] = mean([r[flag] for r in ok if r.get(flag) is not None])
        s["abstention_correct"] = mean([bool(r.get("abstention_correct")) for r in rows])
        out["per_arm"][arm] = s
    a, b = [out["per_arm"][arm] for arm in ARMS]
    for k in a:
        if k not in {"completed", "errors", "judge_completed", "judge_errors"} and a[k] is not None and b[k] is not None:
            out["paired_deltas_with_minus_without"][k] = a[k] - b[k]
    # Strict answer accuracy uses all attempted pairs. Report paired wins/losses explicitly.
    outcomes = {"both_correct": 0, "only_with_correct": 0, "only_without_correct": 0, "both_not_correct": 0}
    for p in pairs:
        l, r = (bool(p["arms"][arm].get("judge", {}).get("correct")) for arm in ARMS)
        outcomes[{(True, True): "both_correct", (True, False): "only_with_correct",
                  (False, True): "only_without_correct", (False, False): "both_not_correct"}[(l, r)]] += 1
    out["strict_answer_outcomes_including_errors"] = outcomes
    judged = [p for p in complete if all("judge" in p["arms"][arm] for arm in ARMS)]
    out["matched_judged_accuracy"] = {
        arm: mean([bool(p["arms"][arm]["judge"]["correct"]) for p in judged])
        for arm in ARMS
    }
    out["linking_changes"] = {k: sum(p["linking_changes"][k] for p in complete)
                               for k in ("atomic_issues", "bm25_top_candidates_membership_changed",
                                         "vector_top_candidates_membership_changed", "seed_membership_changed",
                                         "seed_order_changed")}
    return out


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-provider")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.inspect_only and (not args.output or not args.judge_model):
        parser.error("Full QA requires --output and --judge-model.")
    if args.output and args.output.exists():
        parser.error("Output already exists; use a new filename to preserve previous results.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    raw = args.benchmark.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or "questions" not in data or data.get("article_source_map") is not None:
        parser.error("Use a fact-based benchmark with source groups, not the historical article projection.")
    questions = data["questions"]
    if not questions or len({q["id"] for q in questions}) != len(questions):
        parser.error("Benchmark must contain unique nonempty question IDs.")
    if any(not q.get("required_source_groups") for q in questions if q.get("expected_status", "answerable") == "answerable"):
        parser.error("Every answerable question must have required_source_groups.")
    if args.limit:
        questions = questions[:args.limit]

    settings = Settings(legal_mode=True, evidence_ranking_mode="graph_only", evidence_ordering="original",
                        semantic_traversal_enabled=True, paired_semantic_ablation=False)
    store, report, root = prepare_graph(settings)
    if not report["usable"]:
        raise ValueError("KG lacks reachable citable evidence.")
    if data.get("expected_kg_fingerprint") and data["expected_kg_fingerprint"] != store.profile.fingerprint:
        raise ValueError("Benchmark KG fingerprint does not match configured KG.")
    view, audit = concept_index_view(store)
    print(json.dumps({"dataset_fingerprint": store.profile.fingerprint, **{
        k: v for k, v in audit.items() if k != "changed_concept_uris"
    }}, ensure_ascii=False, indent=2), flush=True)
    if args.inspect_only:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from app.llm.llm_provider import build_pipeline_llm
    embedder = OpenAIEmbedder(settings)
    indices, llm, judge = {}, None, None
    try:
        base, vectors, base_id = open_index(settings, store, root, embedder)
        indices[ARMS[0]] = base
        identity = ablated_index_id(base_id, view)
        experiment = root / "semantic_enrichment_ablation" / identity
        before = embedder.tokens
        altered, hit, unique_embedded = ablated_vectors(
            store, view, vectors, embedder, experiment / "vectors.json", identity)
        setup_tokens = embedder.tokens - before
        if settings.index_backend == "memory":
            indices[ARMS[1]] = MemoryConceptIndex(view, altered)
        else:
            indices[ARMS[1]] = WeaviateConceptIndex(settings, view, altered, identity, prepare=True, reset=False)
        llm = build_pipeline_llm(settings)
        judge_provider = args.judge_provider or settings.pipeline_llm_provider
        judge = build_pipeline_llm(settings.model_copy(update={
            "pipeline_llm_provider": judge_provider, "pipeline_llm_model": args.judge_model}))
        config_names = {
            "legal_mode", "semantic_traversal_enabled", "paired_semantic_ablation", "answer_repair_enabled",
            "evidence_ranking_mode", "descriptor_char_budget", "evidence_window_tokens", "evidence_window_overlap",
            "vector_candidates", "bm25_candidates", "rrf_k", "graph_seeds_per_issue", "beam_width",
            "max_semantic_hops", "dependency_depth", "max_reference_depth", "max_structural_depth",
            "path_decay", "max_edges_per_issue", "max_dependency_nodes", "max_source_expansions",
            "paths_per_evidence", "evidence_candidates", "evidence_context_budget", "max_atomic_issues",
            "planner_max_output_tokens", "reranker_max_output_tokens", "generator_max_output_tokens", "verifier_max_output_tokens",
        }
        result = {
            "experiment": VERSION, "dataset_fingerprint": store.profile.fingerprint,
            "benchmark_sha256": hashlib.sha256(raw).hexdigest(),
            "planned_questions": [q["id"] for q in questions],
            "mode": "graph_only", "index_backend": settings.index_backend,
            "pipeline_provider": settings.pipeline_llm_provider, "pipeline_model": settings.pipeline_llm_model,
            "embedding_model": settings.openai_embedding_model, "judge_provider": judge_provider,
            "judge_model": args.judge_model, "judge_rubric": JUDGE_VERSION,
            "retrieval_config": settings.model_dump(include=config_names),
            "baseline_index_id": base_id, "ablation_index_id": identity,
            "index_audit": {**audit, "cache_hit": hit, "new_unique_concept_embeddings": unique_embedded,
                            "setup_embedding_input_tokens": setup_tokens,
                            "edge_and_evidence_vectors_unchanged": True},
            "shared_planner_and_query_vectors": True,
            "qa_calls_independent": True,
            "status": "running", "pairs": [],
        }
        atomic_write(args.output, result)
        print(f"Ready: {audit['changed_descriptors']} changed descriptors; {setup_tokens} new embedding input tokens.", flush=True)
        for i, q in enumerate(questions):
            order = ARMS if i % 2 == 0 else tuple(reversed(ARMS))
            pair = run_pair(q, store, settings, indices, vectors, llm, embedder, judge, order)
            result["pairs"].append(pair)
            result["summary"] = summarize(result["pairs"])
            atomic_write(args.output, result)
            print(f"{i + 1}/{len(questions)} {q['id']}: " + " | ".join(
                f"{arm}={pair['arms'][arm].get('status', 'error')}" for arm in ARMS), flush=True)
        result["status"] = "complete"
        atomic_write(args.output, result)
        print(json.dumps(result["summary"], indent=2), flush=True)
    finally:
        for index in indices.values():
            index.close()
        embedder.close()
        for service in (llm, judge):
            if service and hasattr(service, "close"):
                service.close()


if __name__ == "__main__":
    main()
