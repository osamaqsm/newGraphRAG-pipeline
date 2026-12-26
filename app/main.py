from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException,Request
from pydantic import BaseModel,Field
from app.config import Settings
from app.pipeline import LegalGraphRAG

class Query(BaseModel):
    question:str=Field(min_length=3)
    include_debug:bool=False

@asynccontextmanager
async def lifespan(app):
    app.state.pipeline=LegalGraphRAG.from_settings(Settings())
    try:yield
    finally:app.state.pipeline.close()
app=FastAPI(title="Ontology-Adaptive Legal GraphRAG",lifespan=lifespan)
@app.get("/health")
def health(request:Request):
    p=request.app.state.pipeline
    return {"status":"ready","concepts":len(p.store.descriptors),"evidence_units":len(p.store.evidence)}
@app.post("/retrieve")
def retrieve(payload:Query,request:Request):
    try:return request.app.state.pipeline.retrieve(payload.question,payload.include_debug)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
@app.post("/ask")
def ask(payload:Query,request:Request):
    try:return request.app.state.pipeline.ask(payload.question,payload.include_debug)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
