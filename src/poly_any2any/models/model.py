from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

from poly_any2any.utils import p1m_src_path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    backbone_name: str = "dual_correctdeepchem_pselfies_shared"
    family: str = "t5"
    use_pretrained: bool = False
    max_new_tokens: int = 128
    d_model: int = 64
    d_ff: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    p1m_src: str = field(default_factory=lambda: str(p1m_src_path()))
    scratch_variant: str = "tiny"
    structure_max_length: int = 192
    translation_max_length: int = 160
    property_hash_buckets: int = 2048


def _stable_bucket(value: str, buckets: int) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % buckets


def _task_value(task: Any) -> str:
    task_type = getattr(task, "task_type", "")
    return task_type.value if hasattr(task_type, "value") else str(task_type)


def _canonical_target_name(task: Any, default: str = "pselfies") -> str:
    value = getattr(task, "canonical_target_type", default)
    return value.value if hasattr(value, "value") else str(value or default)


def _slot_value(slot: Any) -> float | None:
    value = getattr(slot, "categorical_value", None)
    if value is None:
        value = getattr(slot, "value", None)
    if value in {None, "MISSING"}:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _scaled_numeric(value: float | None) -> float:
    if value is None:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    return sign * math.log1p(abs(value))


def _property_name(slot: Any) -> str:
    return str(getattr(slot, "property_name", "unknown") or "unknown")


def _structure_from_mapping(mapping: dict[str, Any] | None) -> tuple[str, str] | None:
    if not mapping:
        return None
    for representation in ("psmiles", "pselfies"):
        value = mapping.get(representation)
        if value:
            return representation, str(value)
    for representation, value in mapping.items():
        if representation in {"smiles", "bigsmiles"} and value:
            return "psmiles", str(value)
    return None


def _import_p1m(p1m_src: str | None = None):
    """Import the p1m_pretrain modules.

    Resolution order:
    1. Vendored copy at ``poly_any2any.src.p1m_pretrain`` (preferred).
    2. ``p1m_src`` argument (path to an external p1m_pretrain repo's ``src``).
    """
    # Try vendored first
    try:
        from p1m_pretrain.dual_tokenizer import (  # type: ignore
            PSELFIES_LANGUAGE_ID,
            PSMILES_LANGUAGE_ID,
            DualTokenizerBundle,
        )
        from p1m_pretrain.modeling import ContinuationModel, masked_mean  # type: ignore
        return DualTokenizerBundle, ContinuationModel, masked_mean, PSMILES_LANGUAGE_ID, PSELFIES_LANGUAGE_ID
    except ImportError:
        pass

    # Fallback: external sibling repo
    if p1m_src is None:
        from poly_any2any.utils.paths import _MISSING_HINT
        raise ImportError(
            "p1m_pretrain not importable and no fallback p1m_src provided.\n\n" + _MISSING_HINT
        )
    source_path = Path(p1m_src).resolve()
    if not source_path.is_dir():
        from poly_any2any.utils.paths import _MISSING_HINT
        raise FileNotFoundError(
            f"p1m_pretrain source directory not found at {source_path}.\n\n" + _MISSING_HINT
        )
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))
    from p1m_pretrain.dual_tokenizer import (  # type: ignore
        PSELFIES_LANGUAGE_ID,
        PSMILES_LANGUAGE_ID,
        DualTokenizerBundle,
    )
    from p1m_pretrain.modeling import ContinuationModel, masked_mean  # type: ignore
    return DualTokenizerBundle, ContinuationModel, masked_mean, PSMILES_LANGUAGE_ID, PSELFIES_LANGUAGE_ID


class SimpleSeq2SeqBackbone(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        pad_token_id: int,
        d_model: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.encoder = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        del attention_mask
        embedded_inputs = self.embedding(input_ids)
        _encoder_outputs, hidden = self.encoder(embedded_inputs)
        if labels is None:
            decoder_input_ids = input_ids
            loss = torch.tensor(0.0, device=input_ids.device)
        else:
            decoder_input_ids = labels.masked_fill(labels == -100, self.pad_token_id)
        decoder_embeddings = self.embedding(decoder_input_ids.clamp_min(0))
        decoder_outputs, _hidden = self.decoder(decoder_embeddings, hidden)
        logits = self.output(self.dropout(decoder_outputs))
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits)

    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
    ) -> torch.Tensor:
        del attention_mask, max_new_tokens
        embedded_inputs = self.embedding(input_ids)
        _encoder_outputs, hidden = self.encoder(embedded_inputs)
        decoder_input_ids = torch.full_like(input_ids, fill_value=self.pad_token_id)
        decoder_embeddings = self.embedding(decoder_input_ids)
        decoder_outputs, _hidden = self.decoder(decoder_embeddings, hidden)
        logits = self.output(decoder_outputs)
        return torch.argmax(logits, dim=-1)


class P1MPathAAdapter(nn.Module):
    """Path A adapter: P1M dual-language encoder plus task heads/decoders."""

    def __init__(
        self,
        *,
        p1m_src: str,
        pretrained_checkpoint: str | Path | None,
        backbone_name: str,
        scratch_variant: str,
        structure_max_length: int,
        translation_max_length: int,
        max_new_tokens: int,
        property_hash_buckets: int,
        dropout: float,
    ) -> None:
        super().__init__()
        (
            DualTokenizerBundle,
            ContinuationModel,
            masked_mean,
            psmiles_language_id,
            pselfies_language_id,
        ) = _import_p1m(p1m_src)
        self.masked_mean = masked_mean
        self.psmiles_language_id = psmiles_language_id
        self.pselfies_language_id = pselfies_language_id
        self.structure_max_length = structure_max_length
        self.translation_max_length = translation_max_length
        self.max_new_tokens = max_new_tokens
        self.property_hash_buckets = property_hash_buckets
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.bundle = DualTokenizerBundle.load(max_len=max(structure_max_length, translation_max_length), use_original_deepchem=True)
        self.continuation = ContinuationModel(
            backbone_name=backbone_name,
            init_mode="scratch",
            translation_vocab_size=1,
            translation_pad_id=0,
            translation_bos_id=0,
            translation_eos_id=0,
            translation_max_length=translation_max_length,
            translation_mask_id=0,
            translation_decoder_layers=2,
            translation_decoder_dropout=dropout,
            view_temperature=0.07,
            backbone_kwargs={"scratch_variant": scratch_variant},
        )
        if pretrained_checkpoint is not None:
            self.load_pretrained_checkpoint(pretrained_checkpoint)
        hidden_size = self.continuation.backbone.config.hidden_size
        self.hidden_size = hidden_size
        self.property_name_embedding = nn.Embedding(property_hash_buckets, hidden_size)
        self.property_feature_projection = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.empty_property_token = nn.Parameter(torch.zeros(hidden_size))
        self.property_memory_norm = nn.LayerNorm(hidden_size)
        self.property_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def load_pretrained_checkpoint(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        self.continuation.load_state_dict(state_dict, strict=True)

    def _device(self) -> torch.device:
        return self._device_anchor.device

    def _language_for_representation(self, representation: str) -> int:
        if representation == "pselfies":
            return self.pselfies_language_id
        return self.psmiles_language_id

    def _tokenizer_for_language(self, language_id: int) -> Any:
        return self.bundle.pselfies_tokenizer if language_id == self.pselfies_language_id else self.bundle.psmiles_tokenizer

    def _pad_sequences(
        self,
        encoded: list[list[int]],
        language_ids: list[int],
        *,
        max_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_ids = [self._tokenizer_for_language(language_id).pad_token_id for language_id in language_ids]
        padded: list[list[int]] = []
        attention_masks: list[list[int]] = []
        for ids, pad_id in zip(encoded, pad_ids, strict=True):
            truncated = ids[:max_length]
            padded.append(truncated + [pad_id] * (max_length - len(truncated)))
            attention_masks.append([1] * len(truncated) + [0] * (max_length - len(truncated)))
        device = self._device()
        return (
            torch.tensor(padded, dtype=torch.long, device=device),
            torch.tensor(attention_masks, dtype=torch.long, device=device),
            torch.tensor(language_ids, dtype=torch.long, device=device),
        )

    def _encode_texts(
        self,
        texts: list[str],
        representations: list[str],
        *,
        max_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        language_ids = [self._language_for_representation(representation) for representation in representations]
        encoded = []
        for text, language_id in zip(texts, language_ids, strict=True):
            tokenizer = self._tokenizer_for_language(language_id)
            encoded.append(tokenizer.encode(text, add_special_tokens=True, max_length=max_length))
        return self._pad_sequences(encoded, language_ids, max_length=max_length)

    def _encode_structures(self, tasks: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        texts: list[str] = []
        representations: list[str] = []
        missing_rows: list[int] = []
        for row, task in enumerate(tasks):
            source = _structure_from_mapping(getattr(task.input_view, "structure", {}))
            if source is None:
                missing_rows.append(row)
                texts.append("C")
                representations.append("psmiles")
            else:
                representation, text = source
                texts.append(text)
                representations.append(representation)
        input_ids, attention_mask, language_ids = self._encode_texts(
            texts,
            representations,
            max_length=self.structure_max_length,
        )
        hidden, pooled = self.continuation.encode(input_ids, attention_mask, language_ids)
        if missing_rows:
            hidden = hidden.clone()
            pooled = pooled.clone()
            attention_mask = attention_mask.clone()
            for row in missing_rows:
                hidden[row].zero_()
                pooled[row].zero_()
                attention_mask[row].zero_()
                attention_mask[row, 0] = 1
        return hidden, pooled, attention_mask

    def _property_name_ids(self, names: list[str]) -> torch.Tensor:
        ids = [_stable_bucket(name, self.property_hash_buckets) for name in names]
        return torch.tensor(ids, dtype=torch.long, device=self._device())

    def _property_features(self, slots: list[Any]) -> torch.Tensor:
        features: list[list[float]] = []
        for slot in slots:
            numeric = _slot_value(slot)
            text_value = getattr(slot, "categorical_value", None)
            if text_value is None:
                text_value = getattr(slot, "value", None)
            categorical_bucket = 0.0
            if numeric is None and text_value not in {None, "MISSING"}:
                categorical_bucket = _stable_bucket(str(text_value), 997) / 996.0
            features.append([
                _scaled_numeric(numeric),
                1.0 if numeric is not None else 0.0,
                categorical_bucket,
                1.0 if text_value in {None, "MISSING"} else 0.0,
            ])
        return torch.tensor(features, dtype=torch.float32, device=self._device())

    def _property_memory(self, tasks: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_slots = max([len(getattr(task.input_view, "properties", [])) for task in tasks] + [1])
        memory_rows: list[torch.Tensor] = []
        mask_rows: list[torch.Tensor] = []
        pooled_rows: list[torch.Tensor] = []
        for task in tasks:
            slots = list(getattr(task.input_view, "properties", []))
            if not slots:
                row_memory = self.empty_property_token.view(1, -1)
                row_mask = torch.ones(1, dtype=torch.long, device=self._device())
            else:
                names = [_property_name(slot) for slot in slots]
                name_embeddings = self.property_name_embedding(self._property_name_ids(names))
                feature_embeddings = self.property_feature_projection(self._property_features(slots))
                row_memory = self.property_memory_norm(name_embeddings + feature_embeddings)
                row_mask = torch.ones(row_memory.size(0), dtype=torch.long, device=self._device())
            if row_memory.size(0) < max_slots:
                padding = torch.zeros(max_slots - row_memory.size(0), self.hidden_size, device=self._device())
                row_memory = torch.cat([row_memory, padding], dim=0)
                row_mask = torch.cat([
                    row_mask,
                    torch.zeros(max_slots - row_mask.size(0), dtype=torch.long, device=self._device()),
                ])
            memory_rows.append(row_memory)
            mask_rows.append(row_mask)
            pooled_rows.append(self.masked_mean(row_memory.unsqueeze(0), row_mask.unsqueeze(0)).squeeze(0))
        return torch.stack(memory_rows), torch.stack(mask_rows), torch.stack(pooled_rows)

    def _target_structure(self, task: Any) -> tuple[str, str] | None:
        canonical = getattr(task.decoding_target, "canonical_structure", None)
        source = _structure_from_mapping(canonical)
        if source is not None:
            return source
        target_representation = getattr(task.decoding_target, "target_representation", None)
        return _structure_from_mapping(target_representation)

    def _translation_loss_for_pairs(
        self,
        *,
        memory: torch.Tensor,
        memory_attention_mask: torch.Tensor,
        targets: list[tuple[str, str]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_texts = [target for _representation, target in targets]
        target_representations = [representation for representation, _target in targets]
        target_ids, _target_attention, target_language_ids = self._encode_texts(
            target_texts,
            target_representations,
            max_length=self.translation_max_length,
        )
        decoder_kwargs = {}
        if getattr(self.continuation.translation_decoder, "requires_target_language_ids", False):
            decoder_kwargs["target_language_ids"] = target_language_ids
        loss, _logits, token_accuracy = self.continuation.translation_decoder(
            memory=memory,
            memory_attention_mask=memory_attention_mask,
            target_ids=target_ids,
            **decoder_kwargs,
        )
        return loss, token_accuracy

    def _structure_translation_loss(self, tasks: list[Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        rows: list[int] = []
        sources: list[tuple[str, str]] = []
        targets: list[tuple[str, str]] = []
        for row, task in enumerate(tasks):
            if _task_value(task) != "REP_TRANSLATE":
                continue
            source = _structure_from_mapping(getattr(task.input_view, "structure", {}))
            target = self._target_structure(task)
            if source is None or target is None:
                continue
            rows.append(row)
            sources.append(source)
            targets.append(target)
        if not rows:
            return None, None
        input_ids, attention_mask, language_ids = self._encode_texts(
            [text for _representation, text in sources],
            [representation for representation, _text in sources],
            max_length=self.structure_max_length,
        )
        memory, _pooled = self.continuation.encode(input_ids, attention_mask, language_ids)
        del rows
        return self._translation_loss_for_pairs(memory=memory, memory_attention_mask=attention_mask, targets=targets)

    def _prop_to_struct_loss(self, tasks: list[Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        selected = []
        targets = []
        for task in tasks:
            if _task_value(task) not in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
                continue
            target = self._target_structure(task)
            if target is None:
                continue
            selected.append(task)
            targets.append(target)
        if not selected:
            return None, None
        memory, memory_mask, _pooled = self._property_memory(selected)
        return self._translation_loss_for_pairs(memory=memory, memory_attention_mask=memory_mask, targets=targets)

    def _property_prediction_loss(self, tasks: list[Any], structure_pooled: torch.Tensor) -> torch.Tensor | None:
        losses: list[torch.Tensor] = []
        for row, task in enumerate(tasks):
            target_properties = list(getattr(task.decoding_target, "properties", []))
            if not target_properties:
                continue
            if _task_value(task) not in {"STRUCT_TO_PROP", "PROCESS_TO_PROP", "COMPLETE_MISSING"}:
                continue
            for slot in target_properties:
                target_value = _slot_value(slot)
                if target_value is None:
                    continue
                name_id = self._property_name_ids([_property_name(slot)])
                name_embedding = self.property_name_embedding(name_id).squeeze(0)
                head_input = torch.cat([structure_pooled[row], name_embedding], dim=0)
                prediction = self.property_head(head_input).squeeze()
                target_tensor = torch.tensor(_scaled_numeric(target_value), dtype=prediction.dtype, device=prediction.device)
                losses.append(F.mse_loss(prediction, target_tensor))
        if not losses:
            return None
        return torch.stack(losses).mean()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        tasks = list(batch.get("task_instances") or [])
        task_indices = batch.get("task_indices")
        if task_indices is not None:
            indices = [int(index) for index in task_indices.detach().cpu().tolist()]
            tasks = [tasks[index] for index in indices]
        if not tasks:
            zero = torch.tensor(0.0, device=self._device(), requires_grad=True)
            return {"loss": zero, "logits": torch.empty(0, device=self._device())}
        _hidden, structure_pooled, _attention_mask = self._encode_structures(tasks)
        loss_terms: list[torch.Tensor] = []
        metrics: dict[str, torch.Tensor] = {}

        property_loss = self._property_prediction_loss(tasks, structure_pooled)
        if property_loss is not None:
            loss_terms.append(property_loss)
            metrics["property_loss"] = property_loss.detach()

        translation_loss, translation_accuracy = self._structure_translation_loss(tasks)
        if translation_loss is not None:
            loss_terms.append(translation_loss)
            metrics["rep_translate_loss"] = translation_loss.detach()
            if translation_accuracy is not None:
                metrics["rep_translate_token_accuracy"] = translation_accuracy.detach()

        prop_to_struct_loss, prop_to_struct_accuracy = self._prop_to_struct_loss(tasks)
        if prop_to_struct_loss is not None:
            loss_terms.append(prop_to_struct_loss)
            metrics["prop_to_struct_loss"] = prop_to_struct_loss.detach()
            if prop_to_struct_accuracy is not None:
                metrics["prop_to_struct_token_accuracy"] = prop_to_struct_accuracy.detach()

        if not loss_terms:
            loss = structure_pooled.sum() * 0.0
        else:
            loss = torch.stack(loss_terms).mean()
        return {"loss": loss, "logits": torch.empty(0, device=self._device()), **metrics}

    def _decode_ids(self, ids: list[int], language_id: int) -> str:
        tokenizer = self._tokenizer_for_language(language_id)
        special_ids = {
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "cls_token_id", None),
            getattr(tokenizer, "sep_token_id", None),
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "mask_token_id", None),
        }
        filtered = [int(idx) for idx in ids if int(idx) not in special_ids]
        if language_id == self.pselfies_language_id:
            pieces = [tokenizer.id_to_token[idx] for idx in filtered if 0 <= idx < len(tokenizer.id_to_token)]
            return "".join(piece for piece in pieces if piece not in {"[UNK]"})
        if hasattr(tokenizer, "decode"):
            try:
                return str(tokenizer.decode(filtered, skip_special_tokens=True)).replace(" ", "")
            except TypeError:
                return str(tokenizer.decode(filtered)).replace(" ", "")
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            return "".join(tokenizer.convert_ids_to_tokens(filtered)).replace("##", "")
        return "".join(str(idx) for idx in filtered)

    def _greedy_decode(self, memory: torch.Tensor, memory_mask: torch.Tensor, target_representation: str) -> str:
        language_id = self._language_for_representation(target_representation)
        tokenizer = self._tokenizer_for_language(language_id)
        bos_id = int(getattr(tokenizer, "bos_token_id", getattr(tokenizer, "cls_token_id", 0)))
        eos_id = int(getattr(tokenizer, "eos_token_id", getattr(tokenizer, "sep_token_id", bos_id)))
        token_ids = torch.full((memory.size(0), 1), bos_id, dtype=torch.long, device=memory.device)
        language_ids = torch.full((memory.size(0),), language_id, dtype=torch.long, device=memory.device)
        decoder = self.continuation.translation_decoder
        for _step in range(max(1, self.max_new_tokens)):
            if getattr(decoder, "requires_target_language_ids", False):
                hidden_states = decoder._embed_targets(token_ids, language_ids)
                target_padding_mask = decoder._padding_mask(token_ids, language_ids)
                memory_padding_mask = ~memory_mask.bool()
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=memory.device, dtype=torch.bool), diagonal=1)
                for layer in decoder.shared_layers:
                    hidden_states = layer(
                        tgt=hidden_states,
                        memory=memory,
                        tgt_mask=causal_mask,
                        tgt_key_padding_mask=target_padding_mask,
                        memory_key_padding_mask=memory_padding_mask,
                    )
                hidden_states = decoder._apply_language_decoder_layers(
                    hidden_states,
                    memory,
                    memory_padding_mask,
                    target_padding_mask,
                    language_ids,
                    causal_mask,
                )
                projected = decoder._project(hidden_states, language_ids)
                _indices, logits = next(iter(projected.values()))
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            else:
                positions = torch.arange(token_ids.size(1), device=memory.device).unsqueeze(0)
                embedded = decoder.embedding(token_ids) + decoder.position_embedding(positions)
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=memory.device, dtype=torch.bool), diagonal=1)
                decoded = decoder.decoder(
                    tgt=embedded,
                    memory=memory,
                    tgt_mask=causal_mask,
                    tgt_key_padding_mask=token_ids.eq(decoder.pad_id),
                    memory_key_padding_mask=~memory_mask.bool(),
                )
                next_token = decoder.output(decoded)[:, -1, :].argmax(dim=-1, keepdim=True)
            token_ids = torch.cat([token_ids, next_token], dim=1)
            if bool(next_token.eq(eos_id).all()):
                break
        text = self._decode_ids(token_ids[0].detach().cpu().tolist(), language_id)
        return text or "[UNK]"

    def generate_texts(self, tasks: list[Any]) -> list[str]:
        outputs: list[str] = []
        for task in tasks:
            task_name = _task_value(task)
            if task_name in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
                target_representation = _canonical_target_name(task)
                memory, memory_mask, _pooled = self._property_memory([task])
                structure = self._greedy_decode(memory, memory_mask, target_representation)
                tag = f"STRUCT_{target_representation.upper()}"
                outputs.append(f"<OUTPUTS>\n<{tag}>{structure}</{tag}>\n</OUTPUTS>")
                continue
            if task_name == "REP_TRANSLATE":
                source = _structure_from_mapping(getattr(task.input_view, "structure", {}))
                target = self._target_structure(task)
                target_representation = target[0] if target is not None else "pselfies"
                if source is None:
                    outputs.append("<OUTPUTS>\n</OUTPUTS>")
                    continue
                input_ids, attention_mask, language_ids = self._encode_texts(
                    [source[1]],
                    [source[0]],
                    max_length=self.structure_max_length,
                )
                memory, _pooled = self.continuation.encode(input_ids, attention_mask, language_ids)
                structure = self._greedy_decode(memory, attention_mask, target_representation)
                outputs.append(
                    f'<OUTPUTS>\n<target_representation type="{target_representation}">{structure}</target_representation>\n</OUTPUTS>'
                )
                continue
            if task_name in {"STRUCT_TO_PROP", "PROCESS_TO_PROP", "COMPLETE_MISSING"}:
                _hidden, pooled, _attention_mask = self._encode_structures([task])
                pieces = ["<OUTPUTS>"]
                for slot in getattr(task.decoding_target, "properties", []):
                    name_id = self._property_name_ids([_property_name(slot)])
                    name_embedding = self.property_name_embedding(name_id).squeeze(0)
                    prediction = self.property_head(torch.cat([pooled[0], name_embedding], dim=0)).squeeze()
                    pieces.append(f'<PROP name="{_property_name(slot)}">{float(prediction.detach().cpu()):.6g}</PROP>')
                pieces.append("</OUTPUTS>")
                outputs.append("\n".join(pieces))
                continue
            outputs.append("<OUTPUTS>\n</OUTPUTS>")
        return outputs


class PolyAny2AnyModel(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str = "dual_correctdeepchem_pselfies_shared",
        canonical_target: str = "pselfies",
        tokenizer: Any,
        family: str = "t5",
        use_pretrained: bool = False,
        max_new_tokens: int = 128,
        d_model: int = 64,
        d_ff: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        p1m_src: str | None = None,
        scratch_variant: str = "tiny",
        structure_max_length: int = 192,
        translation_max_length: int = 160,
        property_hash_buckets: int = 2048,
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        del d_ff, num_heads, use_pretrained
        super().__init__()
        if p1m_src is None:
            p1m_src = str(p1m_src_path())
        self.backbone_name = backbone_name
        self.canonical_target = canonical_target
        self.tokenizer = tokenizer
        self.family = family
        self.max_new_tokens = max_new_tokens
        self.use_path_a = family in {"p1m", "p1m_path_a", "dual"} or backbone_name == "dual_correctdeepchem_pselfies_shared"
        if self.use_path_a:
            self.path_a = P1MPathAAdapter(
                p1m_src=p1m_src,
                pretrained_checkpoint=pretrained_checkpoint,
                backbone_name=backbone_name,
                scratch_variant=scratch_variant,
                structure_max_length=structure_max_length,
                translation_max_length=translation_max_length,
                max_new_tokens=max_new_tokens,
                property_hash_buckets=property_hash_buckets,
                dropout=dropout,
            )
            self.backbone = None
        else:
            self.path_a = None
            self.backbone = SimpleSeq2SeqBackbone(
                vocab_size=max(len(self.tokenizer), 32),
                pad_token_id=self.tokenizer.pad_token_id,
                d_model=d_model,
                num_layers=num_layers,
                dropout=dropout,
            )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "PolyAny2AnyModel":
        tokenizer = config["tokenizer"]
        return cls(
            backbone_name=config.get("backbone_name", config.get("pretrained_name", "dual_correctdeepchem_pselfies_shared")),
            canonical_target=config.get("canonical_target", "pselfies"),
            tokenizer=tokenizer,
            family=config.get("family", "t5"),
            use_pretrained=config.get("use_pretrained", False),
            max_new_tokens=config.get("max_new_tokens", 128),
            p1m_src=config.get("p1m_src", str(p1m_src_path())),
            scratch_variant=config.get("scratch_variant", "tiny"),
            structure_max_length=config.get("structure_max_length", 192),
            translation_max_length=config.get("translation_max_length", 160),
            property_hash_buckets=config.get("property_hash_buckets", 2048),
            pretrained_checkpoint=config.get("pretrained_checkpoint"),
        )

    def forward(self, batch: dict[str, torch.Tensor] | None = None, **kwargs: Any) -> dict[str, torch.Tensor]:
        if batch is None:
            batch = kwargs
        if self.use_path_a:
            assert self.path_a is not None
            return self.path_a(batch)
        assert self.backbone is not None
        outputs = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            labels=batch.get("labels"),
        )
        return {"loss": outputs.loss, "logits": outputs.logits}

    def generate(self, batch: dict[str, torch.Tensor] | None = None, **kwargs: Any) -> torch.Tensor:
        if batch is None:
            batch = kwargs
        if self.use_path_a:
            assert self.path_a is not None
            texts = self.path_a.generate_texts(list(batch.get("task_instances") or []))
            return self.tokenizer.batch_encode(texts)["input_ids"]
        assert self.backbone is not None
        return self.backbone.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            max_new_tokens=self.max_new_tokens,
        )


def build_model(**kwargs: Any) -> PolyAny2AnyModel:
    return PolyAny2AnyModel(**kwargs)
