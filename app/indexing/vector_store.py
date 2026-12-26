"""Stable cached representations, with Weaviate as the production concept index."""
import json,math,time
from contextvars import ContextVar
from pathlib import Path
from app.indexing.representation import stable_id,tokenizer
from app.indexing.search import normalize,cosine,bm25_scores,rank_scores

class OpenAIEmbedder:
    def __init__(self,settings):
        if not settings.openai_api_key: raise ValueError("OPENAI_API_KEY is required for embeddings.")
        from app.llm.openai_service import OpenAIService
        self.service=OpenAIService(settings);self.settings=settings;self.name=settings.openai_embedding_model
        self.tokens=0;self.request_tokens=ContextVar("embedding_request_tokens",default=0)
    def embed(self,texts):
        vectors=[];used=0
        for i in range(0,len(texts),self.settings.embedding_batch_size):
            batch=[x or " " for x in texts[i:i+self.settings.embedding_batch_size]]
            result=self.service.embed_texts(batch)
            self.tokens+=result.input_tokens;used+=result.input_tokens;vectors.extend(result.vectors)
        self.request_tokens.set(used)
        return vectors
    def close(self):self.service.close()

def index_identity(store,settings,embedder_name):
    payload=store.profile.model_dump(mode="json")
    # Preserve pre-v1.1 index identity for unchanged, unscoped profiles.
    for row in payload["properties"]:
        if not row.get("source_text_classes"):row.pop("source_text_classes",None)
    text_signature=stable_id(sorted(store.descriptors.items()),sorted((e.id,e.text) for e in store.edges.values() if "semantic" in e.roles),sorted((e.id,e.context,e.text) for e in store.evidence.values()))
    return stable_id("index-v1",payload,text_signature,embedder_name,settings.descriptor_char_budget,settings.evidence_window_tokens,settings.evidence_window_overlap,getattr(tokenizer(),"name","utf8-bytes"))

def make_vectors(store,embedder):
    texts={**{"concept:"+u:t for u,t in store.descriptors.items()},
           **{"edge:"+e.id:e.text for e in store.edges.values() if "semantic" in e.roles},
           **{"evidence:"+e.id:e.context+"\n"+e.text for e in store.evidence.values()}}
    unique=list(dict.fromkeys(texts.values()))
    vectors=embedder.embed(unique)
    if len(vectors)!=len(unique):raise ValueError("Embedding response count mismatch")
    dims={len(v) for v in vectors}
    if len(dims)!=1 or 0 in dims or any(not math.isfinite(x) for v in vectors for x in v):raise ValueError("Invalid embedding vectors")
    lookup=dict(zip(unique,vectors))
    return {key:lookup[text] for key,text in texts.items()}

def expected_vector_keys(store):
    return {*("concept:"+u for u in store.descriptors),*("edge:"+e.id for e in store.edges.values() if "semantic" in e.roles),*("evidence:"+u for u in store.evidence)}

def load_vectors(path,store,identity):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if data["index_id"]!=identity:raise ValueError("Embedding cache mismatches ontology/profile/config; rerun prepare.")
    vectors=data["vectors"]
    if set(vectors)!=expected_vector_keys(store):raise ValueError("Incomplete embedding cache")
    dims={len(v) for v in vectors.values()}
    if len(dims)!=1 or 0 in dims:raise ValueError("Invalid vector dimensions")
    if any(not math.isfinite(x) for v in vectors.values() for x in v):raise ValueError("Invalid vector value")
    return vectors

def save_vectors(path,identity,vectors):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps({"index_id":identity,"vectors":vectors},separators=(",",":")),encoding="utf-8");tmp.replace(path)

class MemoryConceptIndex:
    """Real dense + BM25 retrieval in RAM. Useful for offline tests and small graphs."""
    def __init__(self,store,vectors):self.store=store;self.vectors=vectors
    def vector(self,q,limit):
        return rank_scores({u:cosine(q,self.vectors["concept:"+u]) for u in self.store.descriptors},limit)
    def lexical(self,q,limit):
        return rank_scores(bm25_scores(q,self.store.descriptors),limit)
    def close(self):pass

class WeaviateConceptIndex:
    def __init__(self,settings,store,vectors,identity,*,prepare=False,reset=False):
        import weaviate
        from weaviate.classes.init import Auth
        from weaviate.classes.config import Configure,Property,DataType,Tokenization,VectorDistances
        from weaviate.util import generate_uuid5
        self.store=store;self.identity=identity
        self.name="LegalConcept_"+identity[:32]
        self.client=None
        error=None
        for attempt in range(settings.weaviate_connection_attempts):
            c=None
            try:
                kw={"http_host":settings.weaviate_http_host,"http_port":settings.weaviate_http_port,"http_secure":False,
                    "grpc_host":settings.weaviate_grpc_host,"grpc_port":settings.weaviate_grpc_port,"grpc_secure":False}
                if settings.weaviate_api_key:kw["auth_credentials"]=Auth.api_key(settings.weaviate_api_key)
                c=weaviate.connect_to_custom(**kw)
                if not c.is_ready():raise RuntimeError("Weaviate not ready")
                self.client=c;break
            except Exception as exc:
                error=exc
                if c:c.close()
                if attempt+1<settings.weaviate_connection_attempts:time.sleep(settings.weaviate_connection_delay_seconds)
        if not self.client:raise RuntimeError("Could not connect to Weaviate") from error
        try:
            if reset and prepare and self.client.collections.exists(self.name):self.client.collections.delete(self.name)
            if not self.client.collections.exists(self.name):
                if not prepare:raise RuntimeError("Concept index missing; run prepare.")
                self.collection=self.client.collections.create(name=self.name,description="Ontology-adaptive semantic concept index "+identity,
                    vector_config=Configure.Vectors.self_provided(vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE)),
                    properties=[Property(name="uri",data_type=DataType.TEXT,tokenization=Tokenization.FIELD,index_searchable=False),
                                Property(name="indexId",data_type=DataType.TEXT,tokenization=Tokenization.FIELD,index_searchable=False),
                                Property(name="searchText",data_type=DataType.TEXT,tokenization=Tokenization.WORD,index_searchable=True)])
                with self.collection.batch.fixed_size(batch_size=settings.weaviate_node_batch_size) as batch:
                    for u,text in store.descriptors.items():
                        batch.add_object(uuid=generate_uuid5({"index":identity,"uri":u}),properties={"uri":u,"indexId":identity,"searchText":normalize(text)},vector=vectors["concept:"+u])
                if self.collection.batch.failed_objects:raise RuntimeError(f"{len(self.collection.batch.failed_objects)} concept insertions failed; rerun prepare --reset.")
            else:self.collection=self.client.collections.use(self.name)
            result=self.collection.aggregate.over_all(total_count=True)
            if result.total_count!=len(store.descriptors):
                raise RuntimeError("Concept index count mismatch; run prepare --reset (only this dataset collection is replaced).")
            # Exact URI membership verification (not just count), robust to stale/corrupt indices.
            actual={obj.properties.get("uri") for obj in self.collection.iterator(return_properties=["uri","indexId"]) if obj.properties.get("indexId")==identity}
            if actual!=set(store.descriptors):raise RuntimeError("Concept index identity/membership mismatch; run prepare --reset.")
        except Exception:
            self.close();raise
    def _ids(self,response):
        return [x.properties["uri"] for x in response.objects if x.properties.get("uri") in self.store.descriptors]
    def vector(self,q,limit):
        return self._ids(self.collection.query.near_vector(near_vector=q,limit=limit,return_properties=["uri"]))
    def lexical(self,q,limit):
        return self._ids(self.collection.query.bm25(query=normalize(q),query_properties=["searchText"],limit=limit,return_properties=["uri"]))
    def close(self):
        if self.client:self.client.close()
