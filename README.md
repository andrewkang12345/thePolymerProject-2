# poly_any2any

Research-grade any-to-any polymer foundation model. Inputs may be arbitrarily sparse and multimodal (structure, properties, process, text); outputs are **selective**: the model only predicts the requested missing modalities, plus one canonical structured target when a structure-generation task requires it.

Default canonical structure target: **pSELFIES**. Auxiliary structure: **pSMILES**. The codebase ships with a vendored backbone (`p1m_pretrain`) and a working web demo, so it runs standalone after `pip install -e .`.

---

## Architecture

### Backbone

A pretrained dual-language encoder (pSMILES + pSELFIES) from `p1m_pretrain` (vendored at `src/p1m_pretrain/`). Backbone variant: `dual_correctdeepchem_pselfies_shared` ("deep"):

- Hidden size **768**, 12 attention heads
- ~8-layer encoder with shared parameters across the two languages
- Vocab sizes: 247 pSELFIES tokens (147 SELFIES atoms + 100 sentinel tokens `<extra_id_0>` … `<extra_id_99>` for T5 span infilling), DeepChem pSMILES tokenizer
- Uses the standard `[At]` (id 81) attachment token to mark polymer attachment points

### Multimodal fusion (any-to-any)

Defined in `shared/shared_model.py:SharedP1MMultimodalAdapter`:

```
Inputs                                Outputs
------                                -------
pSMILES / pSELFIES tokens  --\
  → P1M encoder → [hidden]   |
                             |
property tokens            --|--→ Fusion Transformer (2 layers, norm-first)
  name embedding +           |    → masked-mean pool → [pooled]
  feature MLP                |       \                          \
  + modality embedding       |        → property head            → MSE on properties
                             |       /
task token                 --|      /
  task embedding             |     /
  + modality embedding     --/    /
                                 /
                                v
                       Translation decoder (cross-attends to fused memory)
                            → autoregressive pSELFIES generation
```

- **Property tokens** are not text — they are learned embeddings per property name (2048-bucket stable hash) plus a small MLP over numeric features `[scaled_value, has_value, categorical_bucket, is_missing]`. Property scaling: `sign(x) * log1p(|x|)`.
- **Fusion encoder**: 2-layer Transformer over `[task_tok, structure_tokens, property_tokens]`. Masked-mean pool gives a single vector per example.
- **Property head**: `Linear(2*hidden, hidden) → GELU → Dropout → Linear(hidden, 2)` outputting `(mean, log_variance)` (uncertainty-aware) — see "Cross-task losses" below.
- **Translation decoder**: P1M's `DualLanguageTranslationDecoder` (shared layers + per-language output heads) for autoregressive pSELFIES generation conditioned on fused memory.

### Tasks

Implemented in `src/poly_any2any/tasks/` and wired through `shared/train_ablation_crosstask.py`:

| Task | Encoder input | Decoder target | Loss |
|------|---------------|----------------|------|
| `STRUCT_TO_PROP` | structure (pSMILES) + property name slots (no values) | — (uses property head) | MSE on `mean` (uncertainty head) |
| `PROP_TO_STRUCT` | T5-anchored pSELFIES with all spans masked: `[CLS] <s0> [At] <s1> [At] <s2> [SEP]` + properties | sentinel-framed spans: `<s0> span0 <s1> span1 <s2> span2 [SEP]` | CE on target tokens |
| `PARTIAL_TO_STRUCT` | T5-anchored pSELFIES with random per-region masking (noise_density=0.15) + properties | sentinel-framed spans of masked regions only | CE on target tokens |

### T5-style anchored generation

`[At]` attachment tokens are **always preserved** as anchors in the encoder input, never generated. This matches the polymer chemistry convention where attachment points are scaffolding, not free choice. The model generates **spans between/around** the anchors. See `shared/train_ablation_crosstask.py:_t5_anchor_single` and `shared/serve_shared_webapp.py:_splice_spans`.

For PROP_TO_STRUCT, `noise_density` is sampled uniformly from `[0.7, 1.0]` so the model usually masks all 3 regions (matches inference) but sometimes leaves one visible — preventing the degenerate "dump everything in span0" shortcut that arose when `noise_density` was fixed at 1.0.

### Cross-task consistency losses (ablation D)

`shared/shared_model_crosstask.py:CrossTaskSharedAdapter` adds two auxiliary losses on top of the supervised multitask training:

**1. Generator → Predictor (`gen2pred`)** — uncertainty-gated.
For PROP_TO_STRUCT rows: greedy-decode a polymer from the conditioning properties, re-encode the generated structure, predict properties, penalize mismatch with the conditioned values. Loss is **uncertainty-gated**:

```
loss_g2p_i = exp(-log_var_i) * (pred_mean_i - target_value_i)^2
```

The `log_var` channel of the property head lets the predictor express uncertainty so the generator can't exploit predictor errors on hard properties.

**2. Predictor → Generator (`pred2gen`, positive-only).**
For STRUCT_TO_PROP rows: predict properties (detached gradients), use those predictions to condition the decoder, compute reconstruction CE against the original structure. Apply **positive-only clipping** against an EMA baseline of the running PROP_TO_STRUCT CE:

```
loss_p2g = max(0, ema_baseline - reconstruction_CE)
```

Reward when reconstruction beats baseline; never penalize. This is asymmetric on purpose: properties don't uniquely determine a polymer, so penalizing failed reconstruction would teach the wrong thing.

Both losses are computed **every 4 steps** on a **subsample of 4 examples per batch**, keeping V100 throughput at ~1.1 it/s.

---

## Pretrained checkpoints

All checkpoints are hosted publicly on Hugging Face at
**[andrewkang12345/poly_any2any_checkpoints](https://huggingface.co/andrewkang12345/poly_any2any_checkpoints)**.

| File | Size | Description |
|------|------|-------------|
| [`p1m_polyone1m_mlm_pretrain_latest.pt`](https://huggingface.co/andrewkang12345/poly_any2any_checkpoints/resolve/main/p1m_polyone1m_mlm_pretrain_latest.pt) | 1.4 GB | P1M backbone pretrained with BERT-style MLM on polyOne 1M (legacy backbone — used by ablation D) |
| [`p1m_t5span_pretrain_e2_best.pt`](https://huggingface.co/andrewkang12345/poly_any2any_checkpoints/resolve/main/p1m_t5span_pretrain_e2_best.pt) | 1.8 GB | P1M backbone pretrained with T5 span infilling on pi1m (2 epochs). Recommended starting point. |
| [`any2any_D_orig_best.pt`](https://huggingface.co/andrewkang12345/poly_any2any_checkpoints/resolve/main/any2any_D_orig_best.pt) | 1.4 GB | Any2any ablation D fine-tuned on polyOne 5M from the legacy MLM backbone. Best val/loss ≈ 0.31 |
| [`any2any_D_t5pretrain_best.pt`](https://huggingface.co/andrewkang12345/poly_any2any_checkpoints/resolve/main/any2any_D_t5pretrain_best.pt) | 1.4 GB | Any2any ablation D fine-tuned from the T5-pretrained backbone with random per-region masking for PARTIAL_TO_STRUCT and `noise_density=Uniform[0.7,1.0]` for PROP_TO_STRUCT. Best val/loss ≈ 0.34. **Recommended for inference.** |

Quick download:

```bash
# via huggingface_hub (already a project dep)
python -c "
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id='andrewkang12345/poly_any2any_checkpoints',
    filename='any2any_D_t5pretrain_best.pt',
    cache_dir='./ckpts',
)
print(path)
"

# or just curl
curl -L -o any2any_D_t5pretrain_best.pt \
  https://huggingface.co/andrewkang12345/poly_any2any_checkpoints/resolve/main/any2any_D_t5pretrain_best.pt
```

To launch the webapp on the recommended checkpoint:
```bash
POLY_ANY2ANY_CHECKPOINT=./ckpts/any2any_D_t5pretrain_best.pt \
PORT=7860 python shared/serve_shared_webapp.py
```

## Performance

### Pretraining (T5 span infilling on pi1m, 2 epochs, 2× V100-32GB)

- Wall time: **3h 40m**
- Final train losses: `mlm=0.82`, `trans=0.78`, `view=0.013`
- Final val losses: `mlm=0.99`, `trans=1.32`, `view=0.097` (`view_top1=98.9%`, `translation_token_accuracy=68.1%`)
- Train-val gap on `mlm` is moderate (+20%); translation head is starting to overfit. Pretraining was still slowly improving at end of epoch 2.

**Downstream eval** — 5-fold linear probes (50 epochs each) on 8 polymer property tasks:

| Task | R² (mean ± std) | RMSE (mean ± std) | n |
|------|-----------------|--------------------|---|
| Eat | **0.9487 ± 0.0194** | 0.081 ± 0.021 | 390 |
| Egb | 0.9027 ± 0.0192 | 0.601 ± 0.052 | 561 |
| Eea | 0.8805 ± 0.0273 | 0.372 ± 0.046 | 368 |
| Egc | 0.8671 ± 0.0160 | 0.569 ± 0.035 | 3380 |
| Nc | 0.8222 ± 0.0265 | 0.100 ± 0.012 | 382 |
| Ei | 0.7911 ± 0.0327 | 0.444 ± 0.032 | 370 |
| EPS | 0.7465 ± 0.0464 | 0.550 ± 0.053 | 382 |
| Xc | 0.2991 ± 0.0905 | 19.64 ± 1.03 | 432 |
| **Mean** | **0.7822** | — | — |

Wandb runs:

- pretraining: https://wandb.ai/andrewkang12345-carnegie-mellon-university/p1m-fullscale/runs/c1e2yysa
- downstream eval (8 tasks): project `p1m-downstream-eval`

### Any2any cross-task ablation D (T5-pretrained backbone + gen2pred + pred2gen + T5-anchored)

Trained on polyOne 5M for 20,000 steps, batch 48, lr=2e-5 (AdamW, flat), single V100-16GB, ~6h 13m.

Best **val/loss = 0.34** at step 19,000 (4× reduction vs step 500 = 1.42).

| Step | Train loss | Val loss |
|------|-----------|----------|
| 500 | 0.62 | 0.617 |
| 2,500 | 0.56 | 0.506 |
| 5,000 | 0.51 | 0.462 |
| 10,000 | 0.46 | 0.411 |
| 15,000 | 0.40 | 0.342 |
| **19,000** | **0.42** | **0.338** ← best |
| 20,000 | 0.33 | 0.341 |

Sub-loss magnitudes: `gen2pred` ≈ 0.001–0.007 (very small — the uncertainty-gated MSE doesn't dominate), `pred2gen` ≈ 0 most steps (positive-only clipping rarely fires). The auxiliary losses act as regularizers more than primary signal.

Wandb run: `poly-any2any-ablation/runs/cycgpkht`.

### Hyperparameters

| | Pretraining | Any2any D |
|---|-------------|-----------|
| Backbone | dual_correctdeepchem_pselfies_shared (deep) | same, init from pretraining best.pt |
| Batch size | 128 (per GPU) × 2 GPUs | 48 (single GPU) |
| Learning rate | 5e-5 (AdamW, flat) | 2e-5 (AdamW, flat) |
| Weight decay | 0.01 | 0.01 |
| Mixed precision | fp16 (V100), bf16 (A100/H100) | fp16 (V100) |
| Span infilling noise density | 0.15 | 0.15 (PARTIAL), uniform[0.7, 1.0] (PROP) |
| Task mix | n/a | 50% S2P, 25% P2S, 25% PARTIAL |
| `gen2pred` weight | n/a | 0.1 |
| `pred2gen` weight | n/a | 0.1 |
| Consistency cadence | n/a | every 4 steps, subsample 4 |
| Max sequence lengths | 192 (encoder), 160 (target) | 192 / 160 |
| Total steps | 15,440 (2 epochs of pi1m) | 20,000 |

---

## Repository layout

```text
poly_any2any/
  src/
    p1m_pretrain/                  # vendored backbone (tokenizer, modeling, decoder, …)
    poly_any2any/
      cli/                         # CLI entrypoints
      data/                        # dataset loaders, normalization, collator
      models/                      # the SharedPolyAny2AnyModel + adapters
      tasks/                       # task masking + builders
      training/                    # Hydra-based training loop
      evaluation/                  # eval routines
      schema/                      # PolymerExample schema, IO
      serialization/               # XML input/output serialization
      utils/                       # paths, seed
  shared/
    shared_model.py                # SharedP1MMultimodalAdapter (base, current)
    shared_model_crosstask.py      # CrossTaskSharedAdapter (with gen2pred/pred2gen)
    train_ablation_crosstask.py    # Current ablation training script
    serve_shared_webapp.py         # FastAPI webapp serving STRUCT_TO_PROP / PROP_TO_STRUCT
    build_polyone_tensor_cache.py  # Build pre-tokenized polyone tensor cache
    compare_ablations.py           # Generate ablation comparison report
    slurm_ablation_*.sh            # Bridges-2 SLURM submission scripts
    run_polyone_5m_*.sh            # legacy: pre-cross-task DDP training scripts
    train_polyone_5m_*.py          # legacy: pre-cross-task training entrypoints
    webapp/static/                 # Browser UI (HTML/CSS/JS)
  configs/                         # Hydra configs (data, model, task, training, eval, ablation)
  scripts/                         # Thin CLI wrappers (train, evaluate, normalize_dataset, …)
  unshared/                        # legacy: separate-encoder Path A model + scripts/webapp
  tests/                           # pytest suite
  pyproject.toml
  README.md
```

### Vendored `p1m_pretrain` modules

`src/p1m_pretrain/` ships with the subset of `p1m_pretrain_experiments` needed to run training/inference standalone:

- `dual_tokenizer.py` (DeepChem pSMILES + pSELFIES)
- `dual_language_model.py` (DualLanguageTranslationDecoder)
- `modeling.py` (`ContinuationModel`, `masked_mean`)
- `experimental_backbone.py` (encoder layers)
- `pselfies.py` (`proxy_pselfies_from_psmiles`, `RepresentationVocab`)
- `deepchem_original_tokenizer.py`
- `span_infilling.py` (T5 region-masking helpers)
- `paths.py` (lean version — no `paths.txt` required)
- `_pselfies_vocab.json` (precomputed 247-token vocab so the tokenizer bootstraps without the pi1m parquet)
- `__init__.py` (deliberately empty — full pretraining `train.py` is **not** bundled)

Override behavior with environment variables:
- `P1M_PRETRAIN_ROOT=/path/to/p1m_pretrain_experiments` — use an external full repo (for fresh pretraining or transpolymer/mmpolymer downstream eval)
- `P1M_CACHE_DIR=/path/to/cache` — relocate HF tokenizer cache (default `<repo>/cache`)

The resolver in `src/poly_any2any/utils/paths.py` tries the vendored copy first, then `P1M_PRETRAIN_ROOT`, then a sibling dir, then a legacy hardcoded path.

---

## Quickstart

Use Python 3.11.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[chem,dev]"
```

Run a toy normalization and training flow:

```bash
python scripts/normalize_dataset.py data=toy
python scripts/build_mixture.py data=toy
python scripts/train.py data=toy model=t5_small task=selective_any_to_any training=toy
python scripts/evaluate.py data=toy checkpoint=outputs/train/toy/latest.pt
```

### Run the cross-task ablation D (current production training)

```bash
# 1. Build the polyOne 5M tensor cache (one-time, requires the polyOne parquet files)
python shared/build_polyone_tensor_cache.py \
  --polyone-root data/raw/polyone_100m \
  --output-dir shared/cache/polyone5m_tensor_v1 \
  --max-records 5000000

# 2. Train (single GPU, V100-16GB; ~6h on V100, ~3h on A100)
python shared/train_ablation_crosstask.py \
  --run-name crosstask_t5anchor_D \
  --output-dir shared/outputs/ablation_crosstask/D \
  --cache-dir shared/cache/polyone5m_tensor_v1 \
  --pretrained-checkpoint <path/to/pretrained-best.pt> \
  --batch-size 48 --steps 20000 \
  --learning-rate 2e-5 \
  --gen2pred-weight 0.1 --pred2gen-weight 0.1 \
  --consistency-every-n-steps 4 --consistency-subsample 4 \
  --partial-structure-mask-probability 0.15
```

Or submit on PSC Bridges-2:

```bash
sbatch shared/slurm_ablation_D_after_t5pretrain.sh
```

### Run the webapp

```bash
PORT=7860 python shared/serve_shared_webapp.py
# POLY_ANY2ANY_CHECKPOINT=<path>  to pick a specific checkpoint
# POLY_ANY2ANY_DEVICE=cuda:0      to force a device
```

The webapp supports STRUCT_TO_PROP, PROP_TO_STRUCT, and PARTIAL_TO_STRUCT, with sampling controls (`do_sample`, `temperature`, `top_p`, `top_k`) for generation. PROP_TO_STRUCT uses T5-anchored decoding and splices `[At]` tokens back into the output.

---

## Data Policy

Source-specific loaders live in `src/poly_any2any/data/loaders/`. All loaders normalize to the shared polymer schema and preserve:

- source name and source record id
- provenance type (experimental / simulated / predicted)
- label origin and quality
- units, conditions, uncertainty
- raw text snippets separate from structured fields

`src/poly_any2any/data/normalization/models.py` defines `PolymerExample`, `PropertySlot`, `StructureFields`, `ProcessFields`, etc.

### Subset selection

The polyOne 5M cache is built by `shared/build_polyone_tensor_cache.py`, which reads parquet files in alphabetical order (`polyOne_aa.parquet`, `polyOne_ab.parquet`, …) and takes the first N records that have valid pSMILES + pSELFIES + at least one numeric property. The 1M subset is the first 20 of 100 shards. Order is reproducible across machines using the same polyOne release.

---

## Task Policy

The selective-output policy is intentional:

- `STRUCT_TO_PROP` predicts only requested properties.
- `PROP_TO_STRUCT` and `PARTIAL_TO_STRUCT` predict canonical structure plus any requested support fields.
- `REP_TRANSLATE` only emits the target representation.
- `COMPLETE_MISSING` emits only the missing slots.

There is no default full-reconstruction objective.

---

## Cluster / SLURM

`shared/slurm_*.sh` are PSC Bridges-2 SLURM scripts. They:

1. `module load anaconda3/2024.10-1`
2. Activate a conda env with PyTorch (build instructions are in `psc_bridges_setup.txt` if it ships with your fork)
3. Set `WANDB_MODE=offline` (compute nodes lack outbound auth)
4. Resolve the vendored `p1m_pretrain` automatically; no `P1M_PRETRAIN_ROOT` required if the vendored copy is present

After a run completes, sync wandb to cloud from a login node:
```bash
WANDB_API_KEY=<key> wandb sync <run-dir>
```

---

## Extending

- **New dataset**: add a loader under `src/poly_any2any/data/loaders/`, a config under `configs/data/`, and a dataset card under `docs/templates/`.
- **New model**: add an adapter under `src/poly_any2any/models/` (or a new `shared/*_model.py`), expose via `configs/model/`.
- **New task**: extend the masking/builder logic in `src/poly_any2any/tasks/masking.py` and the loss routing in the adapter's `forward_cached_tensors`.

---

## Notes on stale / legacy code

- `shared/train_polyone_5m_shared.py`, `shared/train_polyone_5m_cached_shared.py`, and the matching `shared/run_polyone_5m_*.sh` are pre-cross-task training scripts. They still work but the cross-task ablation (D) is the recommended path.
- `unshared/` contains the older Path A (separate-encoder) model. Kept as reference; not actively maintained.
- `shared/run_train_then_webapp.sh` and `shared/run_cached_*` are convenience wrappers for older pipelines.

For new work, use `shared/train_ablation_crosstask.py` and `shared/serve_shared_webapp.py`.
