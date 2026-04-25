"""Vendored subset of ``p1m_pretrain`` for poly_any2any standalone use.

Bundled modules:
  - dual_tokenizer
  - dual_language_model
  - modeling
  - upstream
  - experimental_backbone
  - pselfies
  - deepchem_original_tokenizer
  - span_infilling
  - paths (lean form — no paths.txt required)

Not bundled:
  - train, data, bigsmiles, smi_ted_*  (only needed for full p1m pretraining)
"""
