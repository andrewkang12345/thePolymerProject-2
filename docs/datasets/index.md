# Dataset Cards

This directory documents the Phase 2 dataset adapters used by `poly_any2any`.

The current implementation is fixture-backed for reproducibility. Each loader normalizes raw records into the shared polymer example schema, preserves provenance, and avoids scraping or brittle source-specific logic.

## Implemented adapters

- [OMG](./omg.md)
- [Khazana](./khazana.md)
- [OpenPoly](./openpoly.md)
- [PolyMetriX](./polymetrix.md)
- [HTP-MD](./htp-md.md)
- [PI1M](./pi1m.md)
- [BigSMILES conversion](./bigsmiles-conversion.md)
- [ToPoRg](./toporg.md)

