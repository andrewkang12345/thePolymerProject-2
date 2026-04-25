from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from poly_any2any.models.model import (
    SimpleSeq2SeqBackbone,
    _import_p1m,
    _property_name,
    _scaled_numeric,
    _slot_value,
    _stable_bucket,
    _structure_from_mapping,
)


TASK_BUCKETS = 32
STRUCTURE_TYPE_ID = 0
PROPERTY_TYPE_ID = 1
TASK_TYPE_ID = 2


def _task_value(task: Any) -> str:
    task_type = getattr(task, "task_type", "")
    return task_type.value if hasattr(task_type, "value") else str(task_type)


def _canonical_target_name(task: Any, default: str = "pselfies") -> str:
    value = getattr(task, "canonical_target_type", default)
    return value.value if hasattr(value, "value") else str(value or default)


def _target_structure(task: Any) -> tuple[str, str] | None:
    canonical = getattr(task.decoding_target, "canonical_structure", None)
    source = _structure_from_mapping(canonical)
    if source is not None:
        return source
    target_representation = getattr(task.decoding_target, "target_representation", None)
    return _structure_from_mapping(target_representation)


def _inverse_scaled_numeric(value: float | str | None) -> float | None:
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


class SharedP1MMultimodalAdapter(nn.Module):
    """Shared multimodal Path A adapter.

    Structure tokens from the P1M encoder and learned property tokens are routed
    through the same fusion Transformer. Scalar prediction and structure
    generation then consume that shared memory.
    """

    def __init__(
        self,
        *,
        p1m_src: str | None = None,
        pretrained_checkpoint: str | Path | None,
        backbone_name: str,
        scratch_variant: str,
        structure_max_length: int,
        translation_max_length: int,
        max_new_tokens: int,
        property_hash_buckets: int,
        dropout: float,
        fusion_layers: int = 2,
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
        num_heads = self.continuation.backbone.config.num_attention_heads
        self.hidden_size = hidden_size
        self.property_name_embedding = nn.Embedding(property_hash_buckets, hidden_size)
        self.property_feature_projection = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.task_embedding = nn.Embedding(TASK_BUCKETS, hidden_size)
        self.modality_embedding = nn.Embedding(3, hidden_size)
        self.property_memory_norm = nn.LayerNorm(hidden_size)
        self.input_memory_norm = nn.LayerNorm(hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.fusion_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=fusion_layers,
            norm=nn.LayerNorm(hidden_size),
        )
        self.property_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def load_pretrained_checkpoint(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        model_sd = self.continuation.state_dict()
        filtered = {}
        for k, v in state_dict.items():
            if k not in model_sd:
                continue
            if v.shape == model_sd[k].shape:
                filtered[k] = v
            elif v.ndim >= 1 and model_sd[k].ndim >= 1 and v.shape[0] < model_sd[k].shape[0] and v.shape[1:] == model_sd[k].shape[1:]:
                expanded = model_sd[k].clone()
                if "bias" in k and expanded.ndim == 1:
                    expanded[v.shape[0]:] = -100.0
                elif "embedding" in k or "embeddings" in k:
                    expanded[v.shape[0]:] = 0.0
                expanded[:v.shape[0]] = v
                filtered[k] = expanded
        self.continuation.load_state_dict(filtered, strict=False)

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

    def _encode_structures(self, tasks: list[Any]) -> tuple[torch.Tensor, torch.Tensor]:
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
        hidden, _pooled = self.continuation.encode(input_ids, attention_mask, language_ids)
        if missing_rows:
            hidden = hidden.clone()
            attention_mask = attention_mask.clone()
            for row in missing_rows:
                hidden[row].zero_()
                attention_mask[row].zero_()
        return hidden, attention_mask

    def _property_name_ids(self, names: list[str]) -> torch.Tensor:
        ids = [_stable_bucket(name, self.property_hash_buckets) for name in names]
        return torch.tensor(ids, dtype=torch.long, device=self._device())

    def _task_ids(self, tasks: list[Any]) -> torch.Tensor:
        ids = [_stable_bucket(_task_value(task), TASK_BUCKETS) for task in tasks]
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

    def _property_tokens(self, slots: list[Any]) -> torch.Tensor:
        names = [_property_name(slot) for slot in slots]
        name_embeddings = self.property_name_embedding(self._property_name_ids(names))
        feature_embeddings = self.property_feature_projection(self._property_features(slots))
        type_ids = torch.full((len(slots),), PROPERTY_TYPE_ID, dtype=torch.long, device=self._device())
        return self.property_memory_norm(name_embeddings + feature_embeddings + self.modality_embedding(type_ids))

    def _shared_memory(self, tasks: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        structure_hidden, structure_mask = self._encode_structures(tasks)
        task_tokens = self.task_embedding(self._task_ids(tasks))
        task_type_ids = torch.full((len(tasks),), TASK_TYPE_ID, dtype=torch.long, device=self._device())
        task_tokens = task_tokens + self.modality_embedding(task_type_ids)

        rows: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        struct_type = self.modality_embedding(
            torch.full((self.structure_max_length,), STRUCTURE_TYPE_ID, dtype=torch.long, device=self._device())
        )
        for row, task in enumerate(tasks):
            pieces = [task_tokens[row].view(1, -1)]
            row_mask = [torch.ones(1, dtype=torch.long, device=self._device())]
            if bool(structure_mask[row].any()):
                pieces.append(structure_hidden[row] + struct_type)
                row_mask.append(structure_mask[row].long())
            slots = list(getattr(task.input_view, "properties", []))
            if slots:
                pieces.append(self._property_tokens(slots))
                row_mask.append(torch.ones(len(slots), dtype=torch.long, device=self._device()))
            row_memory = self.input_memory_norm(torch.cat(pieces, dim=0))
            rows.append(row_memory)
            masks.append(torch.cat(row_mask, dim=0))

        max_len = max(row.size(0) for row in rows)
        padded_rows: list[torch.Tensor] = []
        padded_masks: list[torch.Tensor] = []
        for row_memory, row_mask in zip(rows, masks, strict=True):
            if row_memory.size(0) < max_len:
                pad_len = max_len - row_memory.size(0)
                row_memory = torch.cat([row_memory, torch.zeros(pad_len, self.hidden_size, device=self._device())], dim=0)
                row_mask = torch.cat([row_mask, torch.zeros(pad_len, dtype=torch.long, device=self._device())], dim=0)
            padded_rows.append(row_memory)
            padded_masks.append(row_mask)
        memory = torch.stack(padded_rows, dim=0)
        memory_mask = torch.stack(padded_masks, dim=0)
        fused = self.fusion_encoder(memory, src_key_padding_mask=~memory_mask.bool())
        pooled = self.masked_mean(fused, memory_mask)
        return fused, memory_mask, pooled

    def _shared_memory_from_tensors(
        self,
        *,
        structure_input_ids: torch.Tensor,
        structure_attention_mask: torch.Tensor,
        structure_language_ids: torch.Tensor,
        property_name_ids: torch.Tensor,
        property_features: torch.Tensor,
        property_mask: torch.Tensor,
        task_ids: torch.Tensor,
        use_structure: torch.Tensor,
        use_properties: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        structure_hidden, _structure_pooled = self.continuation.encode(
            structure_input_ids,
            structure_attention_mask,
            structure_language_ids,
        )
        structure_mask = structure_attention_mask.long() * use_structure.long().unsqueeze(1)
        structure_type_ids = torch.full_like(structure_attention_mask.long(), STRUCTURE_TYPE_ID)
        structure_tokens = structure_hidden + self.modality_embedding(structure_type_ids)

        task_tokens = self.task_embedding(task_ids)
        task_type_ids = torch.full_like(task_ids, TASK_TYPE_ID)
        task_tokens = task_tokens + self.modality_embedding(task_type_ids)

        property_tokens = self.property_name_embedding(property_name_ids.long())
        batch_size, max_properties = property_name_ids.shape
        flat_features = property_features.reshape(batch_size * max_properties, property_features.size(-1)).float()
        feature_tokens = self.property_feature_projection(flat_features).reshape(batch_size, max_properties, self.hidden_size)
        property_type_ids = torch.full_like(property_name_ids.long(), PROPERTY_TYPE_ID)
        property_tokens = self.property_memory_norm(
            property_tokens + feature_tokens + self.modality_embedding(property_type_ids)
        )
        active_property_mask = property_mask.long() * use_properties.long().unsqueeze(1)

        memory = self.input_memory_norm(torch.cat([task_tokens.unsqueeze(1), structure_tokens, property_tokens], dim=1))
        memory_mask = torch.cat(
            [
                torch.ones(batch_size, 1, dtype=torch.long, device=self._device()),
                structure_mask,
                active_property_mask,
            ],
            dim=1,
        )
        fused = self.fusion_encoder(memory, src_key_padding_mask=~memory_mask.bool())
        pooled = self.masked_mean(fused, memory_mask)
        return fused, memory_mask, pooled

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

    def _structure_translation_loss(
        self,
        tasks: list[Any],
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        rows = []
        targets = []
        for row, task in enumerate(tasks):
            if _task_value(task) != "REP_TRANSLATE":
                continue
            if _structure_from_mapping(getattr(task.input_view, "structure", {})) is None:
                continue
            target = _target_structure(task)
            if target is None:
                continue
            rows.append(row)
            targets.append(target)
        if not rows:
            return None, None
        index = torch.tensor(rows, dtype=torch.long, device=self._device())
        return self._translation_loss_for_pairs(
            memory=memory.index_select(0, index),
            memory_attention_mask=memory_mask.index_select(0, index),
            targets=targets,
        )

    def _prop_to_struct_loss(
        self,
        tasks: list[Any],
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        rows = []
        targets = []
        for row, task in enumerate(tasks):
            if _task_value(task) not in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
                continue
            target = _target_structure(task)
            if target is None:
                continue
            rows.append(row)
            targets.append(target)
        if not rows:
            return None, None
        index = torch.tensor(rows, dtype=torch.long, device=self._device())
        return self._translation_loss_for_pairs(
            memory=memory.index_select(0, index),
            memory_attention_mask=memory_mask.index_select(0, index),
            targets=targets,
        )

    def _property_prediction_loss(self, tasks: list[Any], pooled: torch.Tensor) -> torch.Tensor | None:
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
                prediction = self.property_head(torch.cat([pooled[row], name_embedding], dim=0)).squeeze()
                target_tensor = torch.tensor(_scaled_numeric(target_value), dtype=prediction.dtype, device=prediction.device)
                losses.append(F.mse_loss(prediction, target_tensor))
        if not losses:
            return None
        return torch.stack(losses).mean()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if "cached_tensor_batch" in batch:
            return self.forward_cached_tensors(batch)
        tasks = list(batch.get("task_instances") or [])
        task_indices = batch.get("task_indices")
        if task_indices is not None:
            indices = [int(index) for index in task_indices.detach().cpu().tolist()]
            tasks = [tasks[index] for index in indices]
        if not tasks:
            zero = torch.tensor(0.0, device=self._device(), requires_grad=True)
            return {"loss": zero, "logits": torch.empty(0, device=self._device())}

        memory, memory_mask, pooled = self._shared_memory(tasks)
        loss_terms: list[torch.Tensor] = []
        metrics: dict[str, torch.Tensor] = {}

        property_loss = self._property_prediction_loss(tasks, pooled)
        if property_loss is not None:
            loss_terms.append(property_loss)
            metrics["property_loss"] = property_loss.detach()

        translation_loss, translation_accuracy = self._structure_translation_loss(tasks, memory, memory_mask)
        if translation_loss is not None:
            loss_terms.append(translation_loss)
            metrics["rep_translate_loss"] = translation_loss.detach()
            if translation_accuracy is not None:
                metrics["rep_translate_token_accuracy"] = translation_accuracy.detach()

        prop_to_struct_loss, prop_to_struct_accuracy = self._prop_to_struct_loss(tasks, memory, memory_mask)
        if prop_to_struct_loss is not None:
            loss_terms.append(prop_to_struct_loss)
            metrics["prop_to_struct_loss"] = prop_to_struct_loss.detach()
            if prop_to_struct_accuracy is not None:
                metrics["prop_to_struct_token_accuracy"] = prop_to_struct_accuracy.detach()

        loss = torch.stack(loss_terms).mean() if loss_terms else pooled.sum() * 0.0
        return {"loss": loss, "logits": torch.empty(0, device=self._device()), **metrics}

    def forward_cached_tensors(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        task_kind = batch["task_kind"].long()
        struct_task = task_kind.eq(0)
        prop_task = task_kind.eq(1)
        partial_task = task_kind.eq(2)
        prop_like_task = prop_task | partial_task
        property_features = batch["property_features"]
        input_property_features = property_features.clone()
        if "property_dropout_mask" in batch:
            missing = batch["property_dropout_mask"].bool() & batch["property_mask"].bool()
            input_property_features[missing] = input_property_features.new_tensor([0.0, 0.0, 0.0, 1.0])

        memory, memory_mask, pooled = self._shared_memory_from_tensors(
            structure_input_ids=batch["structure_input_ids"].long(),
            structure_attention_mask=batch["structure_attention_mask"].long(),
            structure_language_ids=batch["structure_language_ids"].long(),
            property_name_ids=batch["property_name_ids"].long(),
            property_features=input_property_features,
            property_mask=batch["property_mask"].long(),
            task_ids=batch["task_ids"].long(),
            use_structure=struct_task | partial_task,
            use_properties=prop_like_task,
        )

        loss_terms: list[torch.Tensor] = []
        metrics: dict[str, torch.Tensor] = {}

        property_mask = batch["property_mask"].bool() & struct_task.unsqueeze(1)
        if property_mask.any():
            batch_size, max_properties = batch["property_name_ids"].shape
            name_embeddings = self.property_name_embedding(batch["property_name_ids"].long())
            pooled_expanded = pooled.unsqueeze(1).expand(batch_size, max_properties, self.hidden_size)
            predictions = self.property_head(torch.cat([pooled_expanded, name_embeddings], dim=-1)).squeeze(-1)
            targets = batch["property_values"].float()
            property_loss = F.mse_loss(predictions[property_mask], targets[property_mask])
            loss_terms.append(property_loss)
            metrics["property_loss"] = property_loss.detach()

        if prop_like_task.any():
            prop_indices = prop_like_task.nonzero(as_tuple=True)[0]
            decoder_kwargs = {}
            target_language_ids = batch["target_language_ids"].long().index_select(0, prop_indices)
            if getattr(self.continuation.translation_decoder, "requires_target_language_ids", False):
                decoder_kwargs["target_language_ids"] = target_language_ids
            prop_loss, _logits, token_accuracy = self.continuation.translation_decoder(
                memory=memory.index_select(0, prop_indices),
                memory_attention_mask=memory_mask.index_select(0, prop_indices),
                target_ids=batch["target_ids"].long().index_select(0, prop_indices),
                **decoder_kwargs,
            )
            loss_terms.append(prop_loss)
            metrics["prop_to_struct_loss"] = prop_loss.detach()
            metrics["prop_to_struct_token_accuracy"] = token_accuracy.detach()

        loss = torch.stack(loss_terms).mean() if loss_terms else pooled.sum() * 0.0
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
            memory, memory_mask, pooled = self._shared_memory([task])
            if task_name in {"PROP_TO_STRUCT", "PARTIAL_TO_STRUCT", "CONSTRAINED_DESIGN"}:
                target_representation = _canonical_target_name(task)
                structure = self._greedy_decode(memory, memory_mask, target_representation)
                tag = f"STRUCT_{target_representation.upper()}"
                outputs.append(f"<OUTPUTS>\n<{tag}>{structure}</{tag}>\n</OUTPUTS>")
                continue
            if task_name == "REP_TRANSLATE":
                target = _target_structure(task)
                target_representation = target[0] if target is not None else "pselfies"
                structure = self._greedy_decode(memory, memory_mask, target_representation)
                outputs.append(
                    f'<OUTPUTS>\n<target_representation type="{target_representation}">{structure}</target_representation>\n</OUTPUTS>'
                )
                continue
            if task_name in {"STRUCT_TO_PROP", "PROCESS_TO_PROP", "COMPLETE_MISSING"}:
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


class SharedPolyAny2AnyModel(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str = "dual_correctdeepchem_pselfies_shared",
        canonical_target: str = "pselfies",
        tokenizer: Any,
        family: str = "p1m_shared",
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
        fusion_layers: int = 2,
    ) -> None:
        del d_ff, num_heads, use_pretrained
        super().__init__()
        if p1m_src is None:
            from poly_any2any.utils import p1m_src_path
            p1m_src = str(p1m_src_path())
        self.backbone_name = backbone_name
        self.canonical_target = canonical_target
        self.tokenizer = tokenizer
        self.family = family
        self.max_new_tokens = max_new_tokens
        self.use_shared_path = family in {"p1m_shared", "shared", "dual_shared"} or backbone_name == "dual_correctdeepchem_pselfies_shared"
        if self.use_shared_path:
            self.path_a = SharedP1MMultimodalAdapter(
                p1m_src=p1m_src,
                pretrained_checkpoint=pretrained_checkpoint,
                backbone_name=backbone_name,
                scratch_variant=scratch_variant,
                structure_max_length=structure_max_length,
                translation_max_length=translation_max_length,
                max_new_tokens=max_new_tokens,
                property_hash_buckets=property_hash_buckets,
                dropout=dropout,
                fusion_layers=fusion_layers,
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

    def forward(self, batch: dict[str, torch.Tensor] | None = None, **kwargs: Any) -> dict[str, torch.Tensor]:
        if batch is None:
            batch = kwargs
        if self.use_shared_path:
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
        if self.use_shared_path:
            assert self.path_a is not None
            texts = self.path_a.generate_texts(list(batch.get("task_instances") or []))
            return self.tokenizer.batch_encode(texts)["input_ids"]
        assert self.backbone is not None
        return self.backbone.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            max_new_tokens=self.max_new_tokens,
        )


def build_model(**kwargs: Any) -> SharedPolyAny2AnyModel:
    return SharedPolyAny2AnyModel(**kwargs)
