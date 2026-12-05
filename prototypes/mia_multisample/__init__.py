"""Phase 0 prototypes for multi-sample support in MIA.

See docs/multi-sample-plan.md. Modules:

- channel_matching: match channels across samples by name and position (plan 4.2)
- spatial: affine alignment and resampling onto a sample's reference grid (plan 4.3)
- storage: memory-mapped per-sample matrices and the combined table per technique (plan 4.1)
- pipeline: embedding pipeline with separate fit and transform (plan Phase 4)
- projection: label transfer and out-of-distribution score (plan Phase 4)
- testdata: synthetic multi-sample, multi-technique test data
"""
