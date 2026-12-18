# Release notes — v1.0.0

- Replication runner configured for Brent `BZ=F` instead of WTI `CL=F`.
- Main non-neural tests use 999 permutations; volatility network and bidirectional volatility comparison use 1,999; archived GPU neural tests use 49.
- Includes aggregated result tables, BH/BY recalculations, reconstructed selected Clopper–Pearson intervals, and six publication figures.
- Public release intentionally excludes Yahoo Finance OHLC matrices and row-level daily derived series due provider redistribution terms.
- Includes a valid Colab notebook and figure relabelling script.
- Important limitations are documented in the README.
