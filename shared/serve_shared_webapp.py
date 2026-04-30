#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import sys
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import qrcode
import qrcode.image.svg
import selfies as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from poly_any2any.data.loaders.polyone import POLYONE_PROPERTY_UNITS
from poly_any2any.data.normalization.models import PolymerExample, PropertySlot, PropertyType
from poly_any2any.models.tokenization import build_tokenizer
from poly_any2any.serialization.structured import parse_model_outputs
from poly_any2any.tasks import MaskingConfig, build_task_instance
from shared_model import SharedPolyAny2AnyModel


STATIC_DIR = SHARED / "webapp" / "static"
RUNTIME_DIR = SHARED / "runtime"
PUBLIC_URL_STATUS = RUNTIME_DIR / "quick_tunnel.json"
WEBAPP_CHECKPOINT = SHARED / "outputs" / "train" / "poly_any2any_webapp_latest.pt"
DEFAULT_CHECKPOINT = SHARED / "outputs" / "train" / "polyany2any_shared_polyone5m_no_reptranslate_from_p1m_ddp_4gpu" / "best.pt"
FALLBACK_CHECKPOINTS = [
    WEBAPP_CHECKPOINT,
    DEFAULT_CHECKPOINT,
    SHARED / "outputs" / "train" / "polyany2any_shared_polyone5m_cached_no_reptranslate_ddp_4gpu_bs128" / "best.pt",
    ROOT / "unshared" / "outputs" / "stale_shared_reptranslate_20260413" / "polyany2any_shared_polyone5m_from_p1m_ddp_4gpu" / "best.pt",
]
LOCAL_MODEL_ID = "shared-local"
POLYTAO_MODEL_ID = "polytao-hf"
POLYTAO_REPO_ID = "hkqiu/PolymerGenerationPretrainedModel"

SPECIAL_TOKENS = [
    "<TASK:COMPLETE_MISSING>",
    "<TASK:STRUCT_TO_PROP>",
    "<TASK:PROP_TO_STRUCT>",
    "<TASK:PARTIAL_TO_STRUCT>",
    "<TASK:PROCESS_TO_PROP>",
    "<TASK:CONSTRAINED_DESIGN>",
    "<INPUTS>",
    "<REQUESTED_OUTPUTS>",
    "<OUTPUTS>",
    "<STRUCT_PSELFIES>",
    "<STRUCT_PSMILES>",
    "<STRUCT_BIGSMILES>",
]

# T5-anchored PROP_TO_STRUCT constants (match train_ablation_crosstask.py)
AT_TOKEN_ID = 81       # [At] in pSELFIES vocab
EXTRA_ID_0 = 147       # <extra_id_0> = first sentinel
SENTINEL_ID_1 = 148    # <extra_id_1>
SENTINEL_ID_2 = 149    # <extra_id_2>
CLS_ID = 1
SEP_ID = 2
PAD_ID = 0


def _t5_anchored_encoder_ids(max_len: int) -> tuple[list[int], list[int]]:
    """Build [CLS] <s0> [At] <s1> [At] <s2> [SEP] as the anchored encoder input."""
    ids = [CLS_ID, EXTRA_ID_0, AT_TOKEN_ID, SENTINEL_ID_1, AT_TOKEN_ID, SENTINEL_ID_2, SEP_ID]
    attn = [1] * len(ids)
    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids = ids + [PAD_ID] * pad_len
        attn = attn + [0] * pad_len
    return ids[:max_len], attn[:max_len]


def _splice_spans(token_ids: list[int], tokenizer) -> str:
    """Parse sentinel-framed spans from decoder output and splice [At]s back.

    Expected output format: <s0> span0 <s1> span1 <s2> span2 [SEP]
    Produces: span0 + [At] + span1 + [At] + span2 (as pSELFIES string)
    """
    # Find sentinel positions
    spans: list[list[int]] = [[], [], []]  # span0, span1, span2
    current = -1
    for tid in token_ids:
        if tid == EXTRA_ID_0:
            current = 0
        elif tid == SENTINEL_ID_1:
            current = 1
        elif tid == SENTINEL_ID_2:
            current = 2
        elif tid in (SEP_ID, CLS_ID, PAD_ID, AT_TOKEN_ID):
            continue
        elif tid >= EXTRA_ID_0:
            # any other sentinel -> stop (malformed)
            break
        elif 0 <= current < 3:
            spans[current].append(tid)

    def _decode(ids: list[int]) -> str:
        if not ids:
            return ""
        pieces = [
            tokenizer.id_to_token[idx]
            for idx in ids
            if 0 <= idx < len(tokenizer.id_to_token)
        ]
        return "".join(p for p in pieces if p not in {"[UNK]"})

    at_tok = "[At]"
    return _decode(spans[0]) + at_tok + _decode(spans[1]) + at_tok + _decode(spans[2])


PROPERTY_UNITS = dict(POLYONE_PROPERTY_UNITS)
LOCAL_PROPERTY_OPTIONS = [
    {
        "name": name,
        "units": units,
        "label": f"{name} ({units})" if units else f"{name} (unitless)",
        "default_value": None,
    }
    for name, units in PROPERTY_UNITS.items()
]
DEFAULT_REQUESTED_PROPERTIES = ["Tg", "YM"]
POLYTAO_PROPERTY_DEFAULTS = [
    ("MolWt", "264"),
    ("HeavyAtomCount", "19"),
    ("NHOHCount", "0"),
    ("NOCount", "4"),
    ("NumAliphaticCarbocycles", "1"),
    ("NumAliphaticHeterocycles", "0"),
    ("NumAliphaticRings", "1"),
    ("NumAromaticCarbocycles", "0"),
    ("NumAromaticHeterocycles", "0"),
    ("NumAromaticRings", "0"),
    ("NumHAcceptors", "4"),
    ("NumHDonors", "0"),
    ("NumHeteroatoms", "6"),
    ("NumRotatableBonds", "5"),
    ("RingCount", "1"),
]
POLYTAO_PROPERTY_OPTIONS = [
    {
        "name": name,
        "units": None,
        "label": f"{name} (unitless)",
        "default_value": default_value,
    }
    for name, default_value in POLYTAO_PROPERTY_DEFAULTS
]


def _resolve_checkpoint_path(checkpoint_path: Path | str | None) -> Path:
    if checkpoint_path is not None:
        candidate = Path(checkpoint_path)
        if candidate.exists():
            return candidate
    for candidate in FALLBACK_CHECKPOINTS:
        if candidate.exists():
            return candidate
    return Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT


def _resolve_local_device() -> torch.device:
    requested = os.environ.get("POLY_ANY2ANY_DEVICE")
    if requested:
        return torch.device(requested)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _read_public_url_status() -> dict[str, Any]:
    if not PUBLIC_URL_STATUS.exists():
        return {"public_url": None, "active": False}
    try:
        data = json.loads(PUBLIC_URL_STATUS.read_text(encoding="utf-8"))
    except Exception:
        return {"public_url": None, "active": False}
    if not isinstance(data, dict):
        return {"public_url": None, "active": False}
    return data


def _public_url_or_503() -> str:
    status = _read_public_url_status()
    url = status.get("public_url")
    if not isinstance(url, str) or not url:
        raise HTTPException(status_code=503, detail="No active public tunnel URL is available.")
    return url


def _inverse_scaled_numeric(value: str | float | None) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    sign = -1.0 if numeric < 0 else 1.0
    return sign * math.expm1(abs(numeric))


def _smiles_from_representation(text: str, representation: str) -> str:
    if representation == "pselfies":
        return sf.decoder(text).replace("[At]", "[*]")
    return text.replace("[At]", "[*]")


def _tokenizer_special_token_texts(tokenizer: Any) -> set[str]:
    tokens: set[str] = set()
    special_map = getattr(tokenizer, "special_tokens_map_extended", None) or getattr(tokenizer, "special_tokens_map", {})
    if isinstance(special_map, dict):
        for value in special_map.values():
            if isinstance(value, str):
                tokens.add(value)
            elif isinstance(value, (list, tuple, set)):
                tokens.update(item for item in value if isinstance(item, str))
    return {token for token in tokens if token}


def _sanitize_psmiles_text(text: str | None, extra_tokens: set[str] | None = None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip()
    removable_tokens = {
        "<pad>",
        "<s>",
        "</s>",
        "[PAD]",
        "[CLS]",
        "[SEP]",
    }
    if extra_tokens:
        removable_tokens.update(token for token in extra_tokens if token)
    for token in sorted(removable_tokens, key=len, reverse=True):
        cleaned = cleaned.replace(token, " ")
    cleaned = "".join(cleaned.split())
    return cleaned or None


def _molecule_svg(text: str | None, representation: str | None, label: str) -> dict[str, Any] | None:
    if not text or not representation:
        return None
    original_text = text
    sanitized_text = _sanitize_psmiles_text(text) if representation == "psmiles" else text
    graph: dict[str, Any] = {
        "label": label,
        "representation": representation,
        "text": sanitized_text or text,
    }
    try:
        if Chem is None or rdDepictor is None or rdMolDescriptors is None or rdMolDraw2D is None:
            graph["error"] = "RDKit is not installed, so structure rendering is unavailable."
            return graph
        smiles = _smiles_from_representation(sanitized_text or text, representation)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            graph["error"] = "RDKit could not parse the structure."
            if sanitized_text and sanitized_text != original_text:
                graph["raw_text"] = original_text
            return graph
        rdDepictor.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(420, 280)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        graph["smiles"] = smiles
        if sanitized_text and sanitized_text != original_text:
            graph["raw_text"] = original_text
        graph["formula"] = rdMolDescriptors.CalcMolFormula(mol)
        graph["num_atoms"] = mol.GetNumAtoms()
        graph["num_bonds"] = mol.GetNumBonds()
        graph["svg"] = drawer.GetDrawingText()
    except Exception as exc:
        graph["error"] = str(exc)
    return graph


class ApiModel(BaseModel):
    model_config = {"protected_namespaces": ()}


class PropertyInput(BaseModel):
    name: str
    value: float | str | None = None
    units: str | None = None


class PredictRequest(ApiModel):
    model_id: str = LOCAL_MODEL_ID
    task_type: Literal["STRUCT_TO_PROP", "PROP_TO_STRUCT", "PARTIAL_TO_STRUCT"]
    psmiles: str | None = None
    pselfies: str | None = None
    target_representation: Literal["psmiles", "pselfies"] | None = None
    requested_properties: list[str] = Field(default_factory=list)
    properties: list[PropertyInput] = Field(default_factory=list)
    # Sampling controls (PROP_TO_STRUCT / PARTIAL_TO_STRUCT). Defaults give
    # diverse outputs while staying near the model's preferred distribution.
    do_sample: bool = True
    temperature: float = 0.9
    top_p: float = 0.9
    top_k: int = 0


class PredictResponse(ApiModel):
    model_id: str
    model_label: str
    task_type: str
    raw_output: str
    parsed_output: dict[str, Any]
    property_predictions: list[dict[str, Any]] = Field(default_factory=list)
    molecule_graphs: list[dict[str, Any]] = Field(default_factory=list)
    checkpoint: str | None = None
    device: str


def _source_representation(request: PredictRequest) -> str | None:
    if request.psmiles:
        return "psmiles"
    if request.pselfies:
        return "pselfies"
    return None


def _local_unit_for_property(name: str) -> str | None:
    if name not in PROPERTY_UNITS:
        raise HTTPException(status_code=400, detail=f"Unknown PolyOne property: {name}")
    return PROPERTY_UNITS[name]


def _local_property_slots_for_request(request: PredictRequest) -> list[PropertySlot]:
    if request.task_type == "STRUCT_TO_PROP":
        names = request.requested_properties or DEFAULT_REQUESTED_PROPERTIES
        return [
            PropertySlot(
                property_name=name.strip(),
                property_type=PropertyType.continuous,
                value=0.0,
                units=_local_unit_for_property(name.strip()),
            )
            for name in names
            if name.strip()
        ]
    slots: list[PropertySlot] = []
    for item in request.properties:
        name = item.name.strip()
        if not name:
            continue
        units = _local_unit_for_property(name)
        value: float | str | None = item.value
        property_type = PropertyType.continuous
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                property_type = PropertyType.categorical
        slots.append(
            PropertySlot(
                property_name=name,
                property_type=property_type,
                value=value if property_type == PropertyType.continuous else None,
                categorical_value=str(value) if property_type == PropertyType.categorical and value is not None else None,
                units=units,
            )
        )
    return slots


def _build_local_example(request: PredictRequest) -> PolymerExample:
    structure = {"psmiles": None, "pselfies": None}
    if request.task_type in {"STRUCT_TO_PROP", "PARTIAL_TO_STRUCT"}:
        structure = {
            "psmiles": request.psmiles or None,
            "pselfies": request.pselfies or None,
        }
    return PolymerExample(
        example_id="webapp-input",
        source_name="webapp",
        source_record_id="webapp-input",
        structure=structure,
        properties=_local_property_slots_for_request(request),
        task_candidates=[request.task_type],
    )


def _model_catalog(local_checkpoint: Path) -> list[dict[str, Any]]:
    return [
        {
            "id": LOCAL_MODEL_ID,
            "label": "Shared Any-to-Any (Local Latest)",
            "supported_tasks": ["STRUCT_TO_PROP", "PROP_TO_STRUCT", "PARTIAL_TO_STRUCT"],
            "default_task": "STRUCT_TO_PROP",
            "property_options": LOCAL_PROPERTY_OPTIONS,
            "checkpoint": str(local_checkpoint),
            "supports_structure": True,
            "requires_all_properties": False,
        },
        {
            "id": POLYTAO_MODEL_ID,
            "label": "PolyTAO (Hugging Face)",
            "supported_tasks": ["PROP_TO_STRUCT"],
            "default_task": "PROP_TO_STRUCT",
            "property_options": POLYTAO_PROPERTY_OPTIONS,
            "checkpoint": f"huggingface:{POLYTAO_REPO_ID}",
            "supports_structure": False,
            "requires_all_properties": True,
        },
    ]


class LocalModelService:
    model_id = LOCAL_MODEL_ID
    model_label = "Shared Any-to-Any (Local Latest)"

    def __init__(self, checkpoint_ref: Path) -> None:
        self.checkpoint_ref = checkpoint_ref
        self.device = _resolve_local_device()
        self.tokenizer = build_tokenizer(special_tokens=SPECIAL_TOKENS)
        self.model: SharedPolyAny2AnyModel | None = None
        self.loaded_checkpoint: Path | None = None
        self.loaded_signature: tuple[str, int] | None = None

    def _checkpoint_signature(self) -> tuple[Path, tuple[str, int]]:
        resolved = _resolve_checkpoint_path(self.checkpoint_ref)
        resolved_path = resolved.resolve()
        stat = resolved_path.stat()
        return resolved, (str(resolved_path), int(stat.st_mtime_ns))

    def _generate_t5_aware(self, task: Any, request: PredictRequest) -> str:
        """T5-anchored generation for D-checkpoint (uncertainty head + span decode)."""
        adapter = self.model.path_a
        task_name = request.task_type
        pselfies_tok = adapter.bundle.pselfies_tokenizer
        device = adapter._device()

        if task_name == "STRUCT_TO_PROP":
            # Build memory via standard path
            memory, memory_mask, pooled = adapter._shared_memory([task])
            pieces = ["<OUTPUTS>"]
            for slot in getattr(task.decoding_target, "properties", []):
                name_id = adapter._property_name_ids([(getattr(slot, 'property_name', None) or getattr(slot, 'name', 'UNKNOWN'))])
                name_emb = adapter.property_name_embedding(name_id).squeeze(0)
                cat = torch.cat([pooled[0], name_emb], dim=0).unsqueeze(0)
                mean, _log_var = adapter.property_head(cat)
                pieces.append(
                    f'<PROP name="{(getattr(slot, 'property_name', None) or getattr(slot, 'name', 'UNKNOWN'))}">{float(mean.detach().cpu().item()):.6g}</PROP>'
                )
            pieces.append("</OUTPUTS>")
            return "\n".join(pieces)

        if task_name in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
            # Build T5-anchored encoder input
            max_len = adapter.structure_max_length
            ids, attn = _t5_anchored_encoder_ids(max_len)
            inp_ids = torch.tensor([ids], dtype=torch.long, device=device)
            inp_attn = torch.tensor([attn], dtype=torch.long, device=device)
            # pSELFIES language id
            lang = torch.tensor([adapter.pselfies_language_id], dtype=torch.long, device=device)

            # Encode this anchored structure input
            struct_hidden, _ = adapter.continuation.encode(inp_ids, inp_attn, lang)

            # Build property tokens from the task
            slots = list(getattr(task.input_view, "properties", []))
            if slots:
                prop_tokens = adapter._property_tokens(slots)
            else:
                prop_tokens = torch.zeros(0, adapter.hidden_size, device=device)

            # Task embedding for PARTIAL_TO_STRUCT (anchored generation uses structure)
            from shared_model import STRUCTURE_TYPE_ID, TASK_TYPE_ID
            task_id = torch.tensor([2], dtype=torch.long, device=device)  # PARTIAL_TO_STRUCT
            task_tok = adapter.task_embedding(task_id) + adapter.modality_embedding(
                torch.tensor([TASK_TYPE_ID], dtype=torch.long, device=device)
            )
            struct_type = adapter.modality_embedding(
                torch.full((max_len,), STRUCTURE_TYPE_ID, dtype=torch.long, device=device)
            )

            # Assemble memory: [task_tok] [structure tokens] [property tokens]
            pieces = [task_tok, struct_hidden[0] + struct_type]
            mask_pieces = [torch.ones(1, dtype=torch.long, device=device), inp_attn[0]]
            if prop_tokens.size(0) > 0:
                pieces.append(prop_tokens)
                mask_pieces.append(torch.ones(prop_tokens.size(0), dtype=torch.long, device=device))
            memory = adapter.input_memory_norm(torch.cat(pieces, dim=0)).unsqueeze(0)
            memory_mask = torch.cat(mask_pieces, dim=0).unsqueeze(0)
            fused = adapter.fusion_encoder(memory, src_key_padding_mask=~memory_mask.bool())

            # Greedy decode to get sentinel-framed spans
            structure = adapter._greedy_decode(fused, memory_mask, "pselfies")
            # The decoder returns decoded text — but we want raw token ids to splice.
            # Redo decode capturing token ids instead of text.
            structure_ids = self._greedy_decode_ids(
                adapter, fused, memory_mask,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                do_sample=request.do_sample,
            )
            pselfies_str = _splice_spans(structure_ids, pselfies_tok)

            tag = "STRUCT_PSELFIES"
            return f"<OUTPUTS>\n<{tag}>{pselfies_str}</{tag}>\n</OUTPUTS>"

        # Fallback
        return adapter.generate_texts([task])[0]

    def _greedy_decode_ids(
        self,
        adapter: Any,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 0,
        do_sample: bool = True,
    ) -> list[int]:
        """Decode returning raw token ids (for span splicing).

        Seeds decoder with <extra_id_0> (=147) since T5-anchored training used
        target = <s0> span0 <s1> span1 <s2> span2 [SEP]. The decoder is fed
        target[:-1], so it expects <s0> as its first input token.

        - do_sample=True (default): nucleus (top-p) + temperature sampling
        - do_sample=False: greedy (argmax)
        """
        language_id = adapter.pselfies_language_id
        tokenizer = adapter._tokenizer_for_language(language_id)
        eos_id = int(getattr(tokenizer, "eos_token_id", getattr(tokenizer, "sep_token_id", 2)))
        token_ids = torch.full((memory.size(0), 1), EXTRA_ID_0, dtype=torch.long, device=memory.device)
        language_ids = torch.full((memory.size(0),), language_id, dtype=torch.long, device=memory.device)
        decoder = adapter.continuation.translation_decoder

        def _pick_next(step_logits: torch.Tensor) -> torch.Tensor:
            if not do_sample or temperature <= 0.0:
                return step_logits.argmax(dim=-1, keepdim=True)
            scaled = step_logits / max(temperature, 1e-6)
            if top_k and top_k > 0:
                k = min(top_k, scaled.size(-1))
                vals, _ = scaled.topk(k, dim=-1)
                threshold = vals[..., -1:].expand_as(scaled)
                scaled = torch.where(scaled < threshold, torch.full_like(scaled, -1e9), scaled)
            probs = torch.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
                cum = sorted_probs.cumsum(dim=-1)
                # Keep tokens up to and including the first whose cumprob exceeds top_p
                keep = cum - sorted_probs <= top_p
                # Always keep the top-1 even if its prob alone > top_p
                keep[..., 0] = True
                masked = sorted_probs * keep.float()
                masked_sum = masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                masked = masked / masked_sum
                # Sample from the truncated distribution
                sampled_sorted_idx = torch.multinomial(masked, num_samples=1)
                sampled = sorted_idx.gather(-1, sampled_sorted_idx)
                return sampled
            return torch.multinomial(probs, num_samples=1)

        for _step in range(max(1, adapter.max_new_tokens)):
            if getattr(decoder, "requires_target_language_ids", False):
                hidden_states = decoder._embed_targets(token_ids, language_ids)
                target_padding_mask = decoder._padding_mask(token_ids, language_ids)
                memory_padding_mask = ~memory_mask.bool()
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(
                    torch.ones(seq_len, seq_len, device=memory.device, dtype=torch.bool),
                    diagonal=1,
                )
                for layer in decoder.shared_layers:
                    hidden_states = layer(
                        tgt=hidden_states, memory=memory, tgt_mask=causal_mask,
                        tgt_key_padding_mask=target_padding_mask,
                        memory_key_padding_mask=memory_padding_mask,
                    )
                hidden_states = decoder._apply_language_decoder_layers(
                    hidden_states, memory, memory_padding_mask,
                    target_padding_mask, language_ids, causal_mask,
                )
                projected = decoder._project(hidden_states, language_ids)
                _indices, logits = next(iter(projected.values()))
                next_token = _pick_next(logits[:, -1, :])
            else:
                positions = torch.arange(token_ids.size(1), device=memory.device).unsqueeze(0)
                embedded = decoder.embedding(token_ids) + decoder.position_embedding(positions)
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(
                    torch.ones(seq_len, seq_len, device=memory.device, dtype=torch.bool),
                    diagonal=1,
                )
                decoded = decoder.decoder(
                    tgt=embedded, memory=memory, tgt_mask=causal_mask,
                    tgt_key_padding_mask=token_ids.eq(decoder.pad_id),
                    memory_key_padding_mask=~memory_mask.bool(),
                )
                next_token = _pick_next(decoder.output(decoded)[:, -1, :])
            token_ids = torch.cat([token_ids, next_token], dim=1)
            if bool(next_token.eq(eos_id).all()):
                break
        return token_ids[0].detach().cpu().tolist()

    def _load_if_needed(self) -> None:
        checkpoint_path, signature = self._checkpoint_signature()
        if self.model is not None and self.loaded_signature == signature:
            return
        model = SharedPolyAny2AnyModel(
            tokenizer=self.tokenizer,
            family="p1m_shared",
            backbone_name="dual_correctdeepchem_pselfies_shared",
            scratch_variant="deep",
            pretrained_checkpoint=None,
            structure_max_length=192,
            translation_max_length=160,
            max_new_tokens=96,
            fusion_layers=2,
        )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_sd = payload["model_state_dict"]

        # Detect uncertainty-aware property head from D-style checkpoints and swap
        # the scalar head for UncertaintyPropertyHead so state_dict keys align.
        has_uncertainty_head = any(
            k.startswith("path_a.property_head.net.") for k in checkpoint_sd
        )
        if has_uncertainty_head:
            from shared_model_crosstask import UncertaintyPropertyHead
            import torch.nn as _nn
            hidden = model.path_a.hidden_size
            model.path_a.property_head = UncertaintyPropertyHead(hidden, dropout=0.1)

        model_sd = model.state_dict()
        filtered_sd = {}
        for k, v in checkpoint_sd.items():
            if k not in model_sd:
                continue
            if v.shape == model_sd[k].shape:
                filtered_sd[k] = v
            elif v.ndim >= 1 and model_sd[k].ndim >= 1 and v.shape[0] < model_sd[k].shape[0] and v.shape[1:] == model_sd[k].shape[1:]:
                # Vocab expansion: copy smaller checkpoint into larger model tensor
                # For bias/embedding, fill expanded slots so they are never selected
                expanded = model_sd[k].clone()
                if "bias" in k and expanded.ndim == 1:
                    expanded[v.shape[0] :] = -100.0
                elif "embedding" in k or "embeddings" in k:
                    expanded[v.shape[0] :] = 0.0
                expanded[: v.shape[0]] = v
                filtered_sd[k] = expanded
        model.load_state_dict(filtered_sd, strict=False)
        model.to(self.device)
        model.eval()
        self.model = model
        self.uses_uncertainty_head = has_uncertainty_head
        self.loaded_checkpoint = checkpoint_path
        self.loaded_signature = signature

    def checkpoint_path(self) -> Path:
        self._load_if_needed()
        assert self.loaded_checkpoint is not None
        return self.loaded_checkpoint

    def health(self) -> dict[str, Any]:
        checkpoint_path = _resolve_checkpoint_path(self.checkpoint_ref)
        return {
            "ok": True,
            "checkpoint": str(checkpoint_path),
            "device": str(self.device),
            "loaded_checkpoint": str(self.loaded_checkpoint) if self.loaded_checkpoint is not None else None,
        }

    def _task_for_request(self, request: PredictRequest):
        example = _build_local_example(request)
        masking = MaskingConfig(
            modality_dropout=0.0,
            property_dropout=0.0,
            structure_dropout=0.0,
            process_dropout=0.0,
            text_dropout=0.0,
        )
        task = build_task_instance(
            example,
            task_type=request.task_type,
            masking_config=masking,
            canonical_target="pselfies",
        )
        if request.task_type == "STRUCT_TO_PROP" and not _source_representation(request):
            raise HTTPException(status_code=400, detail="Provide pSMILES or pSELFIES for STRUCT_TO_PROP.")
        if request.task_type == "PROP_TO_STRUCT" and not request.properties:
            raise HTTPException(status_code=400, detail="Provide at least one property for PROP_TO_STRUCT.")
        if request.task_type == "PARTIAL_TO_STRUCT":
            if not request.properties:
                raise HTTPException(status_code=400, detail="Provide at least one property for PARTIAL_TO_STRUCT.")
            if not _source_representation(request):
                raise HTTPException(status_code=400, detail="Provide partial pSMILES or pSELFIES for PARTIAL_TO_STRUCT.")
        return task

    def predict(self, request: PredictRequest) -> PredictResponse:
        self._load_if_needed()
        assert self.model is not None
        task = self._task_for_request(request)
        assert self.model.path_a is not None
        with torch.inference_mode():
            if request.task_type in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
                raw_output = self._generate_t5_aware(task, request)
            elif getattr(self, "uses_uncertainty_head", False):
                raw_output = self._generate_t5_aware(task, request)
            else:
                raw_output = self.model.path_a.generate_texts([task])[0]
        try:
            parsed = parse_model_outputs(raw_output).model_dump(mode="json")
        except Exception:
            parsed = {"parse_error": True}

        property_predictions = []
        for item in parsed.get("properties", []):
            scaled = item.get("value")
            property_name = item.get("property_name")
            property_predictions.append(
                {
                    "property_name": property_name,
                    "scaled_value": scaled,
                    "value": _inverse_scaled_numeric(scaled),
                    "units": item.get("units") or PROPERTY_UNITS.get(property_name),
                }
            )

        molecule_graphs = []
        source_rep = _source_representation(request)
        if request.task_type in {"STRUCT_TO_PROP", "PARTIAL_TO_STRUCT"} and source_rep is not None:
            source_text = request.psmiles if source_rep == "psmiles" else request.pselfies
            source_graph = _molecule_svg(source_text, source_rep, "Structure input")
            if source_graph is not None:
                molecule_graphs.append(source_graph)
        for representation, text in parsed.get("canonical_structure", {}).items():
            graph = _molecule_svg(text, representation, "Generated structure")
            if graph is not None:
                molecule_graphs.append(graph)

        return PredictResponse(
            model_id=self.model_id,
            model_label=self.model_label,
            task_type=request.task_type,
            raw_output=raw_output,
            parsed_output=parsed,
            property_predictions=property_predictions,
            molecule_graphs=molecule_graphs,
            checkpoint=str(self.checkpoint_path()),
            device=str(self.device),
        )


class PolyTaoService:
    model_id = POLYTAO_MODEL_ID
    model_label = "PolyTAO (Hugging Face)"

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.cache_dir = SHARED / "hf_cache"
        self.model = None
        self.tokenizer = None

    def _load_if_needed(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = AutoTokenizer.from_pretrained(POLYTAO_REPO_ID, cache_dir=self.cache_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(POLYTAO_REPO_ID, cache_dir=self.cache_dir)
        self.model.to(self.device)
        self.model.eval()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "checkpoint": f"huggingface:{POLYTAO_REPO_ID}",
            "device": str(self.device),
            "loaded": self.model is not None,
        }

    def _prompt_from_request(self, request: PredictRequest) -> str:
        if request.task_type != "PROP_TO_STRUCT":
            raise HTTPException(status_code=400, detail="PolyTAO currently supports only property-to-structure generation.")
        values_by_name = {item.name.strip(): item.value for item in request.properties if item.name.strip()}
        prompt_values: list[str] = []
        missing: list[str] = []
        for name, _default in POLYTAO_PROPERTY_DEFAULTS:
            value = values_by_name.get(name)
            if value in {None, ""}:
                missing.append(name)
                continue
            prompt_values.append(str(value).strip())
        if missing:
            raise HTTPException(
                status_code=400,
                detail="PolyTAO requires all 15 properties: " + ", ".join(missing),
            )
        return ",".join(prompt_values)

    def predict(self, request: PredictRequest) -> PredictResponse:
        self._load_if_needed()
        assert self.model is not None
        assert self.tokenizer is not None
        prompt = self._prompt_from_request(request)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated_ids = self.model.generate(**encoded, max_new_tokens=128)
        decoded = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=False)[0]
        generated = _sanitize_psmiles_text(decoded, _tokenizer_special_token_texts(self.tokenizer))
        if not generated:
            raise HTTPException(status_code=502, detail="PolyTAO returned an empty structure after removing special tokens.")
        parsed = {"canonical_structure": {"psmiles": generated}}
        molecule_graphs = []
        graph = _molecule_svg(generated, "psmiles", "Generated structure")
        if graph is not None:
            molecule_graphs.append(graph)
        return PredictResponse(
            model_id=self.model_id,
            model_label=self.model_label,
            task_type=request.task_type,
            raw_output=generated,
            parsed_output=parsed,
            property_predictions=[],
            molecule_graphs=molecule_graphs,
            checkpoint=f"huggingface:{POLYTAO_REPO_ID}",
            device=str(self.device),
        )


def create_app(checkpoint_path: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="Poly Any-to-Any Shared")
    local_service = LocalModelService(_resolve_checkpoint_path(checkpoint_path))
    services: dict[str, Any] = {
        LOCAL_MODEL_ID: local_service,
        POLYTAO_MODEL_ID: PolyTaoService(),
    }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "models": {
                model_id: service.health()
                for model_id, service in services.items()
            },
        }

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        return {"models": _model_catalog(_resolve_checkpoint_path(local_service.checkpoint_ref))}

    @app.get("/api/property-options")
    def property_options(model_id: str = LOCAL_MODEL_ID) -> dict[str, Any]:
        for item in _model_catalog(_resolve_checkpoint_path(local_service.checkpoint_ref)):
            if item["id"] == model_id:
                return {"properties": item["property_options"]}
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")

    @app.get("/api/public-url")
    def public_url() -> dict[str, Any]:
        status = _read_public_url_status()
        return {
            "public_url": status.get("public_url"),
            "active": bool(status.get("active")),
            "updated_at": status.get("updated_at"),
            "target_url": status.get("target_url"),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/public-url-qr.svg")
    def public_url_qr() -> Response:
        url = _public_url_or_503()
        image = qrcode.make(url, image_factory=qrcode.image.svg.SvgImage, box_size=8, border=2)
        return Response(content=image.to_string(), media_type="image/svg+xml")

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        service = services.get(request.model_id)
        if service is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {request.model_id}")
        return service.predict(request)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app(os.environ.get("POLY_ANY2ANY_CHECKPOINT"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
