"""Cross-task consistency extensions for SharedP1MMultimodalAdapter.

Adds two auxiliary losses on top of the standard supervised multitask training:

1. **gen2pred** (Generator -> Predictor consistency):
   Generate a polymer from properties, re-encode it, predict properties,
   penalize mismatch.  Uncertainty-gated so the generator cannot exploit
   predictor errors on hard properties.

2. **pred2gen** (Predictor -> Generator, positive-only):
   Predict properties from a structure, use those predictions to condition
   the generator, compute reconstruction CE.  Only reward when reconstruction
   beats the running baseline -- never penalize, because properties do not
   uniquely determine a polymer.

Also provides constrained decoding that enforces attachment-token counts.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from shared_model import (
    SharedP1MMultimodalAdapter,
    STRUCTURE_TYPE_ID,
    TASK_TYPE_ID,
    _scaled_numeric,
)


class UncertaintyPropertyHead(nn.Module):
    """Property head that outputs (mean, log_variance)."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[..., 0], out[..., 1]


class CrossTaskSharedAdapter(SharedP1MMultimodalAdapter):
    """SharedP1MMultimodalAdapter with cross-task consistency losses."""

    def __init__(
        self,
        *,
        enable_gen2pred: bool = False,
        enable_pred2gen: bool = False,
        enable_validity_constraints: bool = False,
        gen2pred_weight: float = 0.1,
        pred2gen_weight: float = 0.1,
        consistency_subsample: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.enable_gen2pred = enable_gen2pred
        self.enable_pred2gen = enable_pred2gen
        self.enable_validity_constraints = enable_validity_constraints
        self.gen2pred_weight = gen2pred_weight
        self.pred2gen_weight = pred2gen_weight
        self.consistency_subsample = consistency_subsample

        # Replace the scalar property head with uncertainty-aware head
        hidden_size = self.hidden_size
        dropout = self.property_head[2].p  # extract dropout rate from existing head
        self.property_head = UncertaintyPropertyHead(hidden_size, dropout)

        # EMA of prop_to_struct CE for positive-only baseline
        self.register_buffer("pred2gen_baseline_ema", torch.tensor(5.0))
        self._ema_momentum = 0.99

        # Cache attachment token id for validity constraints
        self._attachment_token_id: int | None = None

    def _get_attachment_token_id(self) -> int:
        if self._attachment_token_id is None:
            tok = self.bundle.pselfies_tokenizer
            # Look for [*] or [At] style attachment tokens
            for token_str in ("[*]", "[*:1]", "[At]"):
                if hasattr(tok, "token_to_id"):
                    tid = tok.token_to_id.get(token_str)
                elif hasattr(tok, "convert_tokens_to_ids"):
                    tid = tok.convert_tokens_to_ids(token_str)
                else:
                    tid = None
                if tid is not None and tid >= 0:
                    self._attachment_token_id = int(tid)
                    return self._attachment_token_id
            # Fallback: search id_to_token
            if hasattr(tok, "id_to_token"):
                for idx, t in enumerate(tok.id_to_token):
                    if t in ("[*]", "[*:1]", "[At]"):
                        self._attachment_token_id = idx
                        return idx
            self._attachment_token_id = -1  # not found
        return self._attachment_token_id

    # ------------------------------------------------------------------
    # Override property prediction to use uncertainty head
    # ------------------------------------------------------------------

    def forward_cached_tensors(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Same as parent but uses (mean, log_var) property head."""
        task_kind = batch["task_kind"].long()
        struct_task = task_kind.eq(0)
        prop_task = task_kind.eq(1)
        partial_task = task_kind.eq(2)
        prop_like_task = prop_task | partial_task
        property_features = batch["property_features"]
        input_property_features = property_features.clone()
        if "property_dropout_mask" in batch:
            missing = batch["property_dropout_mask"].bool() & batch["property_mask"].bool()
            input_property_features[missing] = input_property_features.new_tensor(
                [0.0, 0.0, 0.0, 1.0]
            )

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

        # --- Property prediction loss (struct -> prop) ---
        property_mask_bool = batch["property_mask"].bool() & struct_task.unsqueeze(1)
        if property_mask_bool.any():
            batch_size, max_properties = batch["property_name_ids"].shape
            name_embeddings = self.property_name_embedding(
                batch["property_name_ids"].long()
            )
            pooled_expanded = pooled.unsqueeze(1).expand(
                batch_size, max_properties, self.hidden_size
            )
            cat_input = torch.cat([pooled_expanded, name_embeddings], dim=-1)
            pred_mean, _pred_log_var = self.property_head(cat_input)
            targets = batch["property_values"].float()
            property_loss = F.mse_loss(
                pred_mean[property_mask_bool], targets[property_mask_bool]
            )
            loss_terms.append(property_loss)
            metrics["property_loss"] = property_loss.detach()

        # --- Structure generation loss (prop -> struct) ---
        if prop_like_task.any():
            prop_indices = prop_like_task.nonzero(as_tuple=True)[0]
            decoder_kwargs = {}
            target_language_ids = batch["target_language_ids"].long().index_select(
                0, prop_indices
            )
            if getattr(
                self.continuation.translation_decoder,
                "requires_target_language_ids",
                False,
            ):
                decoder_kwargs["target_language_ids"] = target_language_ids
            prop_loss, _logits, token_accuracy = (
                self.continuation.translation_decoder(
                    memory=memory.index_select(0, prop_indices),
                    memory_attention_mask=memory_mask.index_select(0, prop_indices),
                    target_ids=batch["target_ids"].long().index_select(0, prop_indices),
                    **decoder_kwargs,
                )
            )
            loss_terms.append(prop_loss)
            metrics["prop_to_struct_loss"] = prop_loss.detach()
            metrics["prop_to_struct_token_accuracy"] = token_accuracy.detach()
            # Update EMA baseline for pred2gen
            with torch.no_grad():
                self.pred2gen_baseline_ema.mul_(self._ema_momentum).add_(
                    prop_loss.detach() * (1 - self._ema_momentum)
                )

        base_loss = (
            torch.stack(loss_terms).mean()
            if loss_terms
            else pooled.sum() * 0.0
        )

        # --- Cross-task consistency losses ---
        if self.enable_gen2pred:
            gen2pred_loss = self._gen2pred_consistency_loss(batch, memory, memory_mask)
            if gen2pred_loss is not None:
                base_loss = base_loss + self.gen2pred_weight * gen2pred_loss
                metrics["gen2pred_loss"] = gen2pred_loss.detach()

        if self.enable_pred2gen:
            pred2gen_loss = self._pred2gen_consistency_loss(
                batch, memory, memory_mask, pooled
            )
            if pred2gen_loss is not None:
                base_loss = base_loss + self.pred2gen_weight * pred2gen_loss
                metrics["pred2gen_loss"] = pred2gen_loss.detach()

        return {
            "loss": base_loss,
            "logits": torch.empty(0, device=self._device()),
            **metrics,
        }

    # ------------------------------------------------------------------
    # Gen2Pred: generate polymer, re-encode, predict properties, compare
    # ------------------------------------------------------------------

    def _gen2pred_consistency_loss(
        self,
        batch: dict[str, Any],
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        task_kind = batch["task_kind"].long()
        prop_indices = (task_kind.eq(1) | task_kind.eq(2)).nonzero(as_tuple=True)[0]
        if len(prop_indices) == 0:
            return None

        # Subsample to control cost
        n = min(self.consistency_subsample, len(prop_indices))
        if len(prop_indices) > n:
            perm = torch.randperm(len(prop_indices), device=prop_indices.device)[:n]
            prop_indices = prop_indices[perm]

        losses: list[torch.Tensor] = []
        for idx_t in prop_indices:
            idx = idx_t.item()

            # Greedy decode (no grad through discrete generation)
            with torch.no_grad():
                row_memory = memory[idx : idx + 1]
                row_mask = memory_mask[idx : idx + 1]
                if self.enable_validity_constraints:
                    generated_text = self._greedy_decode_constrained(
                        row_memory, row_mask, "pselfies"
                    )
                else:
                    generated_text = self._greedy_decode(
                        row_memory, row_mask, "pselfies"
                    )
            if not generated_text or generated_text == "[UNK]":
                continue

            # Re-encode generated structure
            gen_ids, gen_attn, gen_lang = self._encode_texts(
                [generated_text],
                ["pselfies"],
                max_length=self.structure_max_length,
            )
            gen_hidden, _gen_pooled = self.continuation.encode(
                gen_ids, gen_attn, gen_lang
            )

            # Build a STRUCT_TO_PROP style memory from the generated structure
            struct_task_id = torch.zeros(1, dtype=torch.long, device=self._device())
            task_tok = self.task_embedding(struct_task_id) + self.modality_embedding(
                torch.full(
                    (1,), TASK_TYPE_ID, dtype=torch.long, device=self._device()
                )
            )
            struct_type = self.modality_embedding(
                torch.full(
                    (self.structure_max_length,),
                    STRUCTURE_TYPE_ID,
                    dtype=torch.long,
                    device=self._device(),
                )
            )
            row_mem = self.input_memory_norm(
                torch.cat([task_tok, gen_hidden[0] + struct_type], dim=0)
            ).unsqueeze(0)
            row_mem_mask = torch.cat(
                [torch.ones(1, dtype=torch.long, device=self._device()), gen_attn[0]]
            ).unsqueeze(0)
            fused = self.fusion_encoder(
                row_mem, src_key_padding_mask=~row_mem_mask.bool()
            )
            gen_pooled = self.masked_mean(fused, row_mem_mask)

            # Predict properties from generated structure
            prop_mask = batch["property_mask"][idx].bool()
            if not prop_mask.any():
                continue
            name_ids = batch["property_name_ids"][idx][prop_mask].long()
            name_embs = self.property_name_embedding(name_ids)
            pooled_exp = gen_pooled.expand(name_embs.size(0), -1)
            cat_input = torch.cat([pooled_exp, name_embs], dim=-1)
            pred_mean, pred_log_var = self.property_head(cat_input)

            # Target: the property values that conditioned the generation
            targets = batch["property_values"][idx][prop_mask].float()

            # Uncertainty-gated MSE: precision * (pred - target)^2
            mse = (pred_mean - targets) ** 2
            precision = torch.exp(-pred_log_var.clamp(max=10.0))
            weighted_mse = (precision * mse).mean()
            losses.append(weighted_mse)

        if not losses:
            return None
        return torch.stack(losses).mean()

    # ------------------------------------------------------------------
    # Pred2Gen: predict properties, condition generator, positive-only
    # ------------------------------------------------------------------

    def _pred2gen_consistency_loss(
        self,
        batch: dict[str, Any],
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        pooled: torch.Tensor,
    ) -> torch.Tensor | None:
        task_kind = batch["task_kind"].long()
        struct_indices = task_kind.eq(0).nonzero(as_tuple=True)[0]
        if len(struct_indices) == 0:
            return None

        n = min(self.consistency_subsample, len(struct_indices))
        if len(struct_indices) > n:
            perm = torch.randperm(len(struct_indices), device=struct_indices.device)[:n]
            struct_indices = struct_indices[perm]

        # Get predicted properties (detached -- don't train predictor here)
        with torch.no_grad():
            name_embs = self.property_name_embedding(
                batch["property_name_ids"][struct_indices].long()
            )
            pooled_sel = pooled[struct_indices].unsqueeze(1).expand_as(name_embs)
            pred_mean, _log_var = self.property_head(
                torch.cat([pooled_sel, name_embs], dim=-1)
            )

        # Build synthetic property features from predictions
        syn_features = batch["property_features"][struct_indices].clone()
        prop_mask = batch["property_mask"][struct_indices].bool()
        syn_features[..., 0] = pred_mean.detach()  # already scaled
        syn_features[..., 1] = prop_mask.float()
        syn_features[..., 3] = (~prop_mask).float()

        # Build PROP_TO_STRUCT memory using predicted properties
        prop_task_id = torch.ones(
            len(struct_indices), dtype=torch.long, device=self._device()
        )
        recon_mem, recon_mask, _recon_pooled = self._shared_memory_from_tensors(
            structure_input_ids=batch["structure_input_ids"][struct_indices],
            structure_attention_mask=batch["structure_attention_mask"][struct_indices],
            structure_language_ids=batch["structure_language_ids"][struct_indices],
            property_name_ids=batch["property_name_ids"][struct_indices],
            property_features=syn_features,
            property_mask=batch["property_mask"][struct_indices],
            task_ids=prop_task_id,
            use_structure=torch.zeros(
                len(struct_indices), dtype=torch.bool, device=self._device()
            ),
            use_properties=torch.ones(
                len(struct_indices), dtype=torch.bool, device=self._device()
            ),
        )

        # Compute reconstruction CE
        decoder_kwargs = {}
        target_lang = batch["target_language_ids"][struct_indices].long()
        if getattr(
            self.continuation.translation_decoder,
            "requires_target_language_ids",
            False,
        ):
            decoder_kwargs["target_language_ids"] = target_lang
        recon_ce, _, _ = self.continuation.translation_decoder(
            memory=recon_mem,
            memory_attention_mask=recon_mask,
            target_ids=batch["target_ids"][struct_indices].long(),
            **decoder_kwargs,
        )

        # Positive-only: reward when reconstruction beats EMA baseline
        positive_loss = torch.relu(self.pred2gen_baseline_ema.detach() - recon_ce)
        if positive_loss.item() == 0.0:
            return None
        return positive_loss

    # ------------------------------------------------------------------
    # Constrained greedy decoding
    # ------------------------------------------------------------------

    def _greedy_decode_constrained(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        target_representation: str,
        max_attachment_tokens: int = 2,
    ) -> str:
        """Greedy decode with attachment-token count constraints."""
        language_id = self._language_for_representation(target_representation)
        tokenizer = self._tokenizer_for_language(language_id)
        bos_id = int(
            getattr(
                tokenizer,
                "bos_token_id",
                getattr(tokenizer, "cls_token_id", 0),
            )
        )
        eos_id = int(
            getattr(
                tokenizer,
                "eos_token_id",
                getattr(tokenizer, "sep_token_id", bos_id),
            )
        )
        at_id = self._get_attachment_token_id()

        token_ids = torch.full(
            (memory.size(0), 1), bos_id, dtype=torch.long, device=memory.device
        )
        language_ids = torch.full(
            (memory.size(0),), language_id, dtype=torch.long, device=memory.device
        )
        decoder = self.continuation.translation_decoder
        attachment_count = 0

        for _step in range(max(1, self.max_new_tokens)):
            if getattr(decoder, "requires_target_language_ids", False):
                hidden_states = decoder._embed_targets(token_ids, language_ids)
                target_padding_mask = decoder._padding_mask(token_ids, language_ids)
                memory_padding_mask = ~memory_mask.bool()
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(
                    torch.ones(
                        seq_len, seq_len, device=memory.device, dtype=torch.bool
                    ),
                    diagonal=1,
                )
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
                step_logits = logits[:, -1, :]
            else:
                positions = torch.arange(
                    token_ids.size(1), device=memory.device
                ).unsqueeze(0)
                embedded = decoder.embedding(token_ids) + decoder.position_embedding(
                    positions
                )
                seq_len = token_ids.size(1)
                causal_mask = torch.triu(
                    torch.ones(
                        seq_len, seq_len, device=memory.device, dtype=torch.bool
                    ),
                    diagonal=1,
                )
                decoded = decoder.decoder(
                    tgt=embedded,
                    memory=memory,
                    tgt_mask=causal_mask,
                    tgt_key_padding_mask=token_ids.eq(decoder.pad_id),
                    memory_key_padding_mask=~memory_mask.bool(),
                )
                step_logits = decoder.output(decoded)[:, -1, :]

            # --- Attachment constraint ---
            if at_id >= 0:
                if attachment_count >= max_attachment_tokens:
                    step_logits[:, at_id] = float("-inf")
                # If near end and haven't placed enough attachments, force them
                remaining_steps = self.max_new_tokens - _step - 1
                needed = max_attachment_tokens - attachment_count
                if needed > 0 and remaining_steps <= needed:
                    # Force attachment token
                    next_token = torch.full(
                        (memory.size(0), 1),
                        at_id,
                        dtype=torch.long,
                        device=memory.device,
                    )
                    attachment_count += 1
                    token_ids = torch.cat([token_ids, next_token], dim=1)
                    continue

            next_token = step_logits.argmax(dim=-1, keepdim=True)
            if at_id >= 0 and bool(next_token.eq(at_id).any()):
                attachment_count += 1

            token_ids = torch.cat([token_ids, next_token], dim=1)
            if bool(next_token.eq(eos_id).all()):
                break

        text = self._decode_ids(
            token_ids[0].detach().cpu().tolist(), language_id
        )
        return text or "[UNK]"
