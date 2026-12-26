"""Generic lexical and dense retrieval primitives."""
from collections import Counter
from math import log,sqrt
import re,unicodedata
def normalize(text):
    text=unicodedata.normalize("NFKC",text).casefold()
    # Universal Unicode normalization; Arabic orthographic normalization helps Arabic queries.
    table=str.maketrans({"أ":"ا","إ":"ا","آ":"ا","ٱ":"ا","ى":"ي","ـ":""})
    out=[]
    for ch in text.translate(table):
        if unicodedata.category(ch)=="Mn": continue
        try: out.append(str(unicodedata.decimal(ch)))
        except (ValueError,TypeError): out.append(ch)
    return "".join(out)
def tokens(s): return re.findall(r"[^\W_]+",normalize(s),flags=re.UNICODE)
def cosine(a,b):
    if len(a)!=len(b): raise ValueError("Embedding dimensionality mismatch")
    na=sqrt(sum(x*x for x in a));nb=sqrt(sum(y*y for y in b))
    return max(-1.,min(1.,sum(x*y for x,y in zip(a,b))/(na*nb))) if na and nb else 0.
def ranks_fusion(lists,k=60):
    scores={}
    for items in lists:
        seen=set()
        for rank,item in enumerate(items,1):
            if item in seen:continue
            seen.add(item);scores[item]=scores.get(item,0.)+1/(k+rank)
    return scores
def rank_scores(scores,limit=None):
    ranked=sorted(scores,key=lambda x:(-scores[x],x))
    return ranked[:limit] if limit is not None else ranked
def bm25_scores(query,documents):
    q=set(tokens(query))
    counters={u:Counter(tokens(v)) for u,v in documents.items()}
    n=len(counters)
    if not n or not q:return {}
    avg=sum(sum(x.values()) for x in counters.values())/n or 1
    df=Counter(t for c in counters.values() for t in c if t in q)
    results={}
    for u,c in counters.items():
        length=sum(c.values())
        score=sum(log(1+(n-df[t]+.5)/(df[t]+.5))*c[t]*2.2/(c[t]+1.2*(.25+.75*length/avg)) for t in q if c[t])
        if score>0:results[u]=score
    return results
