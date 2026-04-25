This folder contains the previous unshared Path A fine-tuning scripts, webapp,
and checkpoints. That implementation used separate structure-to-property and
property-to-structure paths:

- structure encoder plus scalar property head for `STRUCT_TO_PROP`
- property memory tokens plus translation decoder for `PROP_TO_STRUCT`

The new implementation lives under `shared/` and routes structure tokens and
property tokens through a shared multimodal fusion encoder before task-specific
heads or decoders.
