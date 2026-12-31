import argparse,json
from pathlib import Path
from app.config import Settings
from app.pipeline import LegalGraphRAG
def main():
    p=argparse.ArgumentParser();p.add_argument("question");p.add_argument("--debug",action="store_true");p.add_argument("--retrieve-only",action="store_true");p.add_argument("--output",type=Path);p.add_argument("--evidence-ranking",choices=["hybrid","graph_only"]);p.add_argument("--no-semantic-traversal",action="store_true");p.add_argument("--traversal",choices=["python","sparql"],help="Graph traversal backend");p.add_argument("--evidence-policy",choices=["legacy","compact","coverage","path_coverage"]);p.add_argument("--evidence-ordering",choices=["original","source_graph","source_hybrid"],help="Order the reached pool: source_hybrid uses local BM25; requires graph_only discovery and compact packing");args=p.parse_args()
    overrides={"evidence_ranking_mode":args.evidence_ranking} if args.evidence_ranking else {}
    if args.no_semantic_traversal:overrides["semantic_traversal_enabled"]=False
    if args.traversal:overrides["traversal_backend"]=args.traversal
    if args.evidence_policy:overrides["evidence_policy"]=args.evidence_policy
    if args.evidence_ordering:overrides["evidence_ordering"]=args.evidence_ordering
    settings=Settings(**overrides)
    model=LegalGraphRAG.from_settings(settings)
    try:
        result=model.retrieve(args.question,args.debug) if args.retrieve_only else model.ask(args.question,args.debug)
        output=json.dumps(result,ensure_ascii=False,indent=2)
        if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(output,encoding="utf-8")
        print(output)
    finally:model.close()
if __name__=="__main__":main()
