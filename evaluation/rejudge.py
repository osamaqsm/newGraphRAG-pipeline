"""Re-score archived final answers with the new rubric, without KG or pipeline calls."""
import argparse
import hashlib
import json
from pathlib import Path
from app.config import Settings
from app.llm.llm_provider import build_pipeline_llm
from evaluation.fact_judge import judge_answer,judge_summary,JUDGE_VERSION


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--judge-model",required=True)
    p.add_argument("--judge-provider",required=True)
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.exists():
        p.error("Output must be a new file; do not overwrite archived results.")
    data=json.loads(args.benchmark.read_text(encoding="utf-8"))
    original=json.loads(args.input.read_text(encoding="utf-8"))
    if isinstance(data,dict) and data.get("article_source_map") is not None:
        p.error("This command is for the fact-based benchmark, not historical article projection.")
    if original.get("benchmark_sha256")!=hashlib.sha256(args.benchmark.read_bytes()).hexdigest():
        p.error("Benchmark SHA-256 differs from the archived run.")
    if isinstance(data,dict) and data.get("expected_kg_fingerprint") and data["expected_kg_fingerprint"]!=original.get("dataset_fingerprint"):
        p.error("Benchmark KG fingerprint differs from the archived run.")
    cases={q["id"]:q for q in (data["questions"] if isinstance(data,dict) else data)}
    if any(r["id"] not in cases or r["question"]!=cases[r["id"]]["question"] for r in original["rows"]):
        p.error("Archived question IDs or text do not match the benchmark.")
    settings=Settings(pipeline_llm_provider=args.judge_provider,pipeline_llm_model=args.judge_model)
    judge=build_pipeline_llm(settings)
    old_summary=original.get("summary",{})
    original["previous_judge_rubric"]=original.get("judge_rubric","legacy")
    original["previous_judge_provider"]=original.get("judge_provider")
    original["previous_judge_model"]=original.get("judge_model")
    original["previous_summary"]=old_summary
    original.update(judge_rubric=JUDGE_VERSION,judge_provider=args.judge_provider,judge_model=args.judge_model)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        for i,row in enumerate(original["rows"],1):
            if "judge" in row:row["previous_judge"]=row.pop("judge")
            if "judge_error" in row:row["previous_judge_error"]=row.pop("judge_error")
            if "result" in row and "error" not in row:
                try:row["judge"]=judge_answer(cases[row["id"]],row["result"],judge)
                except Exception as exc:row["judge_error"]=f"{type(exc).__name__}: {exc}"
            print(f"{i}/{len(original['rows'])} {row['id']} {'judged' if 'judge' in row else 'not judged'}",flush=True)
        original["summary"]={**old_summary,**judge_summary(original["rows"])}
        args.output.write_text(json.dumps(original,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps(original["summary"],ensure_ascii=False,indent=2))
    finally:
        if hasattr(judge,"close"):judge.close()


if __name__=="__main__":main()
