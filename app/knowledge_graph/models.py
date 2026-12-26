"""Typed internal contract; these roles are operational, not ontology IRIs."""
from dataclasses import dataclass, field
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

ClassRole = Literal["semantic_entity","source","container","unknown"]
LegalRole = Literal["rule","right","obligation","condition","exception","definition","consequence","applicability","actor","event","temporal","unknown"]
PropertyRole = Literal["semantic","evidence","structural","reference","source_text","identifier","order","label","description","metadata","literal","ignore","unknown"]
Direction = Literal["forward","reverse","both","none"]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ClassMapping(StrictModel):
    uri: str
    roles: list[ClassRole]
    legal_roles: list[LegalRole]
    rationale: str = ""

class PropertyMapping(StrictModel):
    uri: str
    roles: list[PropertyRole]
    legal_roles: list[LegalRole]
    # Forward denotes subject->object (parent->child for structural links).
    direction: Direction = "forward"
    dependency_direction: Direction = "none"
    rationale: str = ""
    # Empty means the general role mapping applies. Otherwise source_text is restricted
    # to these actual ontology classes (including their subclasses).
    source_text_classes: list[str] = Field(default_factory=list)

class OntologyProfile(StrictModel):
    schema_version: str = "1"
    fingerprint: str
    domain_context: str
    classes: list[ClassMapping]
    properties: list[PropertyMapping]

class ProfileBatch(StrictModel):
    classes: list[ClassMapping]
    properties: list[PropertyMapping]
    domain_context: str

@dataclass(frozen=True)
class Node:
    uri: str
    types: tuple[str,...]
    labels: tuple[str,...]
    descriptions: tuple[str,...]
    roles: frozenset[str]
    legal_roles: frozenset[str]
    facts: tuple[tuple[str,str],...]
    display: str

@dataclass(frozen=True)
class Edge:
    id: str
    subject: str
    predicate: str
    object: str
    roles: frozenset[str]
    legal_roles: frozenset[str]
    direction: str
    dependency_direction: str
    text: str

@dataclass(frozen=True)
class Step:
    edge_id: str
    subject: str
    predicate: str
    object: str
    direction: str
    kind: str
    relevance: float

@dataclass(frozen=True)
class Path:
    seed_uri: str
    node_uri: str
    score: float
    steps: tuple[Step,...] = ()
    visited: tuple[str,...] = ()
    dependency: bool = False

@dataclass(frozen=True)
class Source:
    uri: str
    identifiers: tuple[str,...]
    label: str
    type_labels: tuple[str,...]
    texts: tuple[str,...]
    parents: tuple[str,...]
    order: str
    metadata: tuple[tuple[str,str],...]

@dataclass(frozen=True)
class EvidenceUnit:
    id: str
    source_uri: str
    text: str
    source_text_index: int
    start: int
    end: int
    locator: str
    context: str
    identifiers: tuple[str,...]
    legal_roles: frozenset[str] = frozenset()
    source_metadata: tuple[tuple[str,str],...] = ()

@dataclass
class Candidate:
    evidence: EvidenceUnit
    paths: list[Path] = field(default_factory=list)
    issue_ids: set[str] = field(default_factory=set)
    per_issue_scores: dict[str,float] = field(default_factory=dict)
    score: float = 0.0
    priority: bool = False
    legal_roles: set[str] = field(default_factory=set)
