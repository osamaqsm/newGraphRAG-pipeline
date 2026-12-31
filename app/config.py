"""Generic runtime settings. All domain knowledge comes from the input package."""
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    kg_ttl_path: Path | None = None
    ontology_path: Path | None = Path("data/pilot/ontology.ttl")
    abox_path: Path | None = Path("data/pilot/abox.ttl")
    profile_path: Path | None = None
    artifact_dir: Path = Path("artifacts")
    # Prepare missing dataset artifacts once at startup; disable for frozen replay.
    auto_prepare: bool = True
    pipeline_llm_provider: Literal["openai","anthropic","google","opencode","cohere","ollama"] = "openai"
    pipeline_llm_model: str = "gpt-6-luna"
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_timeout_seconds: float = 120
    openai_max_retries: int = 3
    embedding_batch_size: int = Field(32, ge=1, le=256)
    anthropic_api_key: str = ""
    anthropic_timeout_seconds: float = 120
    anthropic_max_retries: int = 3
    google_api_key: str = ""
    google_timeout_seconds: float = 120
    opencode_api_key: str = ""
    opencode_base_url: str = "https://opencode.ai/zen/go"
    opencode_timeout_seconds: float = 120
    cohere_api_key: str = ""
    cohere_base_url: str = "https://api.cohere.com"
    cohere_timeout_seconds: float = 120
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: float = 600
    ollama_num_ctx: int = 16384
    profile_max_output_tokens: int = Field(12000, ge=1000)
    planner_max_output_tokens: int = Field(3000, ge=128)
    reranker_max_output_tokens: int = Field(3000, ge=128)
    generator_max_output_tokens: int = Field(4000, ge=128)
    verifier_max_output_tokens: int = Field(2500, ge=128)
    profile_batch_size: int = Field(35, ge=1)
    profile_validation_retries: int = Field(2, ge=0, le=5)
    profile_schema_context_chars: int = Field(18000, ge=2000)
    descriptor_char_budget: int = Field(3000, ge=200)
    evidence_window_tokens: int = Field(700, ge=100)
    evidence_window_overlap: int = Field(80, ge=0)
    vector_candidates: int = Field(40, ge=1)
    bm25_candidates: int = Field(40, ge=1)
    rrf_k: int = Field(60, ge=1)
    graph_seeds_per_issue: int = Field(12, ge=1)
    beam_width: int = Field(32, ge=1)
    max_semantic_hops: int = Field(4, ge=0, le=10)
    dependency_depth: int = Field(2, ge=0, le=10)
    max_reference_depth: int = Field(2, ge=0, le=10)
    max_structural_depth: int = Field(2, ge=0, le=10)
    path_decay: float = Field(.85, gt=0, le=1)
    max_edges_per_issue: int = Field(20000, ge=1)
    max_dependency_nodes: int = Field(150, ge=1)
    max_source_expansions: int = Field(300, ge=1)
    paths_per_evidence: int = Field(3, ge=1)
    evidence_candidates: int = Field(20, ge=1)
    evidence_context_budget: int = Field(12000, ge=1000)
    max_atomic_issues: int = Field(5, ge=1, le=20)
    index_backend: Literal["weaviate","memory"] = "weaviate"
    weaviate_api_key: str = ""
    weaviate_http_host: str = "127.0.0.1"
    weaviate_http_port: int = 8080
    weaviate_grpc_host: str = "127.0.0.1"
    weaviate_grpc_port: int = 50051
    weaviate_connection_attempts: int = Field(12, ge=1)
    weaviate_connection_delay_seconds: float = Field(2, ge=.1)
    weaviate_node_batch_size: int = Field(50, ge=1)
    legal_mode: bool = True
    # Graph-only ablation disables source-text similarity, not concept linking.
    evidence_ranking_mode: Literal["hybrid","graph_only"] = "hybrid"
    # Backend selection is independent of evidence-ranking mode.
    traversal_backend: Literal["python", "sparql"] = "python"
    evidence_policy: Literal["legacy","compact","coverage","path_coverage"] = "legacy"
    # Order the reached pool independently of upstream source expansion.
    evidence_ordering: Literal["original","source_graph","source_hybrid"] = "original"
    semantic_traversal_enabled: bool = True
    paired_semantic_ablation: bool = False
    answer_repair_enabled: bool = True

    @model_validator(mode="after")
    def validate_budget(self):
        if self.evidence_ordering != "original" and (self.evidence_ranking_mode != "graph_only" or self.evidence_policy != "compact"):
            raise ValueError("Source ordering requires graph_only source discovery and compact packing")
        if self.paired_semantic_ablation and self.evidence_ordering == "source_hybrid":
            raise ValueError("Strict graph-only semantic ablation cannot use source-text ordering")
        if self.evidence_policy in ("coverage","path_coverage") and self.evidence_ranking_mode!="graph_only":
            raise ValueError("Coverage evidence policy requires graph_only ranking")
        if self.paired_semantic_ablation and (not self.semantic_traversal_enabled or self.evidence_ranking_mode != "graph_only"):
            raise ValueError("Paired semantic ablation requires graph_only with semantic traversal enabled")
        if self.evidence_window_overlap >= self.evidence_window_tokens:
            raise ValueError("evidence window overlap must be smaller than window length")
        return self

def get_settings() -> Settings:
    return Settings()
