"""Score archived final answers only; never call retrieval or generation."""
import argparse,json
from pathlib import Path
from app.config import Settings
from evaluation.reference_judge import evaluate,summary,load_rubric,VERSION,digest
from evaluation.reference_provider import ReferenceProvider
from evaluation.rejudge_v4 import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark","rubric","input","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--judge-provider",default="openai");p.add_argument("--judge-model",required=True)
    p.add_argument("--resume",action="store_true");a=p.parse_args()
    if a.output.resolve() in {a.input.resolve(),a.rubric.resolve(),a.benchmark.resolve()} or a.output.exists()!=a.resume:p.error("Choose a new output or --resume on an interrupted run")
    try:
        gold,meta=load_rubric(a.rubric,a.benchmark);b=json.loads(a.benchmark.read_bytes())
        original=json.loads(a.input.read_bytes())
        if original["benchmark_sha256"]!=meta["benchmark_sha256"]:raise ValueError("Archived benchmark hash mismatch")
        if isinstance(b,dict) and b.get("expected_kg_fingerprint") not in (None,original.get("dataset_fingerprint")):raise ValueError("Archived KG fingerprint mismatch")
        rows=original["rows"]
        if len({r["id"] for r in rows})!=len(rows) or any(r["id"] not in gold or r["question"]!=gold[r["id"]]["question"] for r in rows):raise ValueError("Archived question mismatch")
    except (KeyError,ValueError,OSError) as e:p.error(str(e))
    config={"version":VERSION,"rubric":meta,"input_sha256":digest(a.input.read_bytes()),"judge_provider":a.judge_provider,"judge_model":a.judge_model}
    if a.resume:
        out=json.loads(a.output.read_bytes())
        if out.get("reference_config")!=config or out.get("reference_complete"):p.error("Cannot resume with different configuration or completed run")
        if [(r["id"],r.get("result")) for r in out["rows"]]!=[(r["id"],r.get("result")) for r in rows]:p.error("Checkpoint answer mismatch")
    else:
        out=original
        out["previous_summary"]=out.get("summary",{})
        out["summary"]={k:v for k,v in out["previous_summary"].items() if not k.startswith("judge_") and k not in ("evaluation","evaluation_by_category","abstention_correct","status_based_abstention_accuracy")}
        out.update(reference_config=config,reference_complete=False,previous_judge_rubric=out.get("judge_rubric"),judge_rubric=VERSION,judge_model=a.judge_model,judge_provider=a.judge_provider)
        for r in out["rows"]:
            if "judge" in r:r["previous_judge"]=r.pop("judge")
            if "judge_error" in r:r["previous_judge_error"]=r.pop("judge_error")
            r["expected_status"]=gold[r["id"]]["expected_status"]
        write_json(a.output,out)
    judge=ReferenceProvider(Settings(),a.judge_provider,a.judge_model)
    try:
        for i,r in enumerate(out["rows"],1):
            if "judge" in r or "judge_error" in r:continue
            if "result" not in r or "error" in r:r["judge_error"]="No completed archived answer"
            else:
                g=gold[r["id"]]
                try:r["judge"]=evaluate(g,r["result"],g,judge)
                except Exception as e:r["judge_error"]=f"{type(e).__name__}: {str(e)[:500]}"
            print(f"{i}/{len(out['rows'])} {r['id']} {r.get('judge',{}).get('status','needs_review')}",flush=True);write_json(a.output,out)
        out["summary"]["evaluation"]=summary(out["rows"]);out["reference_complete"]=True
        write_json(a.output,out);print(json.dumps(out["summary"]["evaluation"],indent=2))
    finally:judge.close()
if __name__=="__main__":main()
