# Frozen-feature linear-probe results

The linear probe used frozen Phase 1 visual features. It did not change the Phase 1 model or its inference bundle.

## Results

| Evaluation | Top-1 | Top-5 |
|---|---:|---:|
| Phase 1 zero-shot baseline | 62.7420% | 79.2961% |
| Projected-feature linear probe | 62.5256% | 78.1798% |
| Pooled-feature linear probe | 62.4003% | 79.8542% |

Neither linear head improved Top-1. The pooled-feature head improved Top-5, but that was not enough to replace the original Phase 1 inference bundle.

## Decision

- Keep `phase1/final.pt` and `phase1/inference/` as the release artifacts.
- Do not use `linear_probe/best_linear_probe.pt` for the demo.
- Do not describe the linear probe as encoder fine-tuning or as a change to the SigLIP dual encoder.

The 10% probe-validation subset came from Phase 1's training split, so the encoder had already seen those examples. The test split had also been inspected during model development. These results are useful for comparing the two frozen-feature representations, but they are exploratory rather than an independent benchmark.
