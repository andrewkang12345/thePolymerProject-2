"""Unified normalized polymer schema and task models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProvenanceType(str, Enum):
    experimental = "experimental"
    simulated = "simulated"
    predicted = "predicted"
    extracted = "extracted"
    heuristic = "heuristic"
    curated = "curated"
    fixture = "fixture"


class SourceQuality(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"
    curated = "curated"
    unknown = "unknown"


class PropertyType(str, Enum):
    continuous = "continuous"
    categorical = "categorical"
    text = "text"
    structured = "structured"


class ArchitectureType(str, Enum):
    homopolymer = "homopolymer"
    random_copolymer = "random_copolymer"
    block_copolymer = "block_copolymer"
    graft = "graft"
    ladder = "ladder"
    network = "network"
    unknown = "unknown"


class CanonicalStructureType(str, Enum):
    pselfies = "pselfies"
    psmiles = "psmiles"
    bigsmiles = "bigsmiles"
    selfies = "selfies"
    smiles = "smiles"


class TaskType(str, Enum):
    STRUCT_TO_PROP = "STRUCT_TO_PROP"
    PROP_TO_STRUCT = "PROP_TO_STRUCT"
    PARTIAL_TO_STRUCT = "PARTIAL_TO_STRUCT"
    REP_TRANSLATE = "REP_TRANSLATE"
    COMPLETE_MISSING = "COMPLETE_MISSING"
    PROCESS_TO_PROP = "PROCESS_TO_PROP"
    CONSTRAINED_DESIGN = "CONSTRAINED_DESIGN"


class SourceProvenance(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    source_name: str
    source_record_id: str
    provenance_type: ProvenanceType = ProvenanceType.fixture
    source_quality: SourceQuality = SourceQuality.unknown
    publication_year: int | None = None
    citation: str | None = None
    raw_payload: dict[str, Any] | None = None
    notes: list[str] = Field(default_factory=list)


class StructureFields(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    pselfies: str | None = None
    psmiles: str | None = None
    bigsmiles: str | None = None
    monomer_smiles: list[str] = Field(default_factory=list)
    monomer_selfies: list[str] = Field(default_factory=list)
    repeat_unit_summary: str | None = None
    architecture_type: ArchitectureType = ArchitectureType.unknown
    composition: dict[str, float] = Field(default_factory=dict)
    sequence_stats: dict[str, Any] = Field(default_factory=dict)
    end_groups: list[str] = Field(default_factory=list)
    crosslinkers: list[str] = Field(default_factory=list)
    side_chains: list[str] = Field(default_factory=list)
    mn: float | None = None
    mw: float | None = None
    dispersity: float | None = None


class PropertySlot(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    property_name: str
    property_type: PropertyType = PropertyType.continuous
    value: float | str | bool | None = None
    categorical_value: str | None = None
    units: str | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)
    method: str | None = None
    uncertainty: float | str | None = None
    validity_flag: bool | None = None
    provenance_type: ProvenanceType | None = None
    label_source: str | None = None

    @model_validator(mode="after")
    def validate_value_shape(self) -> "PropertySlot":
        if self.property_type == PropertyType.continuous and self.value is None:
            return self
        if self.property_type == PropertyType.categorical and self.categorical_value is None and self.value is None:
            raise ValueError("categorical property slots require `categorical_value` or `value`")
        return self


class ProcessFields(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    polymerization_route: str | None = None
    catalyst: str | None = None
    initiator: str | None = None
    solvent: str | None = None
    reaction_temperature: str | float | None = None
    reaction_time: str | float | None = None
    processing_method: str | None = None
    annealing: str | None = None
    curing: str | None = None
    film_thickness: str | float | None = None
    morphology: str | None = None


class TextFields(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    polymer_name: str | None = None
    monomer_names: list[str] = Field(default_factory=list)
    application_prompt: str | None = None
    description: str | None = None
    synthesis_notes: str | None = None
    constraints: list[str] = Field(default_factory=list)


class OptionalModalities(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    fingerprint: list[float] | None = None
    graph: dict[str, Any] | None = None
    geometry: dict[str, Any] | None = None
    spectra: dict[str, Any] | None = None
    image_features: dict[str, Any] | None = None
    simulation_observables: dict[str, Any] | None = None


class RetrievalMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    nearest_known_analog_ids: list[str] = Field(default_factory=list)
    novelty_score: float | None = None
    plausibility_score: float | None = None
    synthesizability_score: float | None = None
    training_set_distance: float | None = None
    retrieval_hits: list[dict[str, Any]] = Field(default_factory=list)
    constraint_satisfaction: dict[str, bool] = Field(default_factory=dict)


class OutputRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    kind: str = "property"
    property_name: str | None = None
    representation: str | None = None
    name: str | None = None
    required: bool = True
    units: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def fill_name(self) -> "OutputRequest":
        if self.name is None and self.property_name is not None:
            self.name = self.property_name
        if self.kind == "canonical_structure" and self.representation is None:
            self.representation = CanonicalStructureType.pselfies.value
        return self


class InputView(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    task_token: str | None = None
    structure: dict[str, Any] = Field(default_factory=dict)
    properties: list[PropertySlot] = Field(default_factory=list)
    process: dict[str, Any] = Field(default_factory=dict)
    text: dict[str, Any] = Field(default_factory=dict)
    optional_modalities: dict[str, Any] = Field(default_factory=dict)
    available_modalities: list[str] = Field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


class DecodingTarget(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    canonical_structure: dict[str, Any] | None = None
    properties: list[PropertySlot] = Field(default_factory=list)
    validity: bool | None = None
    uncertainty: dict[str, Any] | None = None
    source_representation: dict[str, Any] | None = None
    target_representation: dict[str, Any] | None = None
    support: dict[str, Any] = Field(default_factory=dict)


class TaskInstance(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    example_id: str = "unknown"
    task_token: str | None = None
    task_type: TaskType | str
    input_view: InputView
    requested_outputs: list[OutputRequest] = Field(default_factory=list)
    decoding_target: DecodingTarget = Field(default_factory=DecodingTarget, alias="output_target")
    metadata: dict[str, Any] = Field(default_factory=dict)
    canonical_target_type: CanonicalStructureType = CanonicalStructureType.pselfies

    @model_validator(mode="after")
    def infer_task_token(self) -> "TaskInstance":
        if self.task_token is None:
            task_value = self.task_type.value if isinstance(self.task_type, TaskType) else self.task_type
            self.task_token = f"<TASK:{task_value}>"
        if not self.input_view.task_token:
            self.input_view.task_token = self.task_token
        return self


class PolymerExample(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    example_id: str
    source_name: str
    source_record_id: str
    provenance_type: ProvenanceType = ProvenanceType.fixture
    source_quality: SourceQuality = SourceQuality.unknown
    task_candidates: list[TaskType | str] = Field(default_factory=list)
    structure: StructureFields = Field(default_factory=StructureFields)
    properties: list[PropertySlot] = Field(default_factory=list)
    process: ProcessFields = Field(default_factory=ProcessFields)
    text: TextFields = Field(default_factory=TextFields)
    optional_modalities: OptionalModalities = Field(default_factory=OptionalModalities)
    provenance: SourceProvenance | None = None
    retrieval_metadata: RetrievalMetadata = Field(default_factory=RetrievalMetadata)
    raw_payload: dict[str, Any] | None = None
    raw_text_snippets: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    dataset_split: str | None = None

    @model_validator(mode="after")
    def fill_provenance(self) -> "PolymerExample":
        if self.provenance is None:
            self.provenance = SourceProvenance(
                source_name=self.source_name,
                source_record_id=self.source_record_id,
                provenance_type=self.provenance_type,
                source_quality=self.source_quality,
                raw_payload=self.raw_payload,
            )
        return self

    def canonical_structure(self) -> str | None:
        for candidate in (self.structure.pselfies, self.structure.psmiles, self.structure.bigsmiles):
            if candidate:
                return candidate
        return None

    def structure_key(self) -> tuple[str, str, str]:
        canonical = self.canonical_structure() or ""
        return (
            canonical.strip().lower(),
            self.text.polymer_name.strip().lower() if self.text.polymer_name else "",
            self.source_name.strip().lower(),
        )

    def property_names(self) -> list[str]:
        return [slot.property_name for slot in self.properties]


@dataclass(frozen=True)
class FrozenTaskSpec:
    task_token: str
    canonical_structure_type: CanonicalStructureType = CanonicalStructureType.pselfies
