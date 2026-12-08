# Equal-count token pooling smoke

The completed frozen diagnostic motivates separating target affinity from source affinity. The prospective 8/255 smoke changes only CLIP ViT-L/14 pooling at the four existing layers. Compare 128 tokens ranked lowest by clean feature norm with a deterministic random 128-token subset at each layer. Both conditions retain the previous class reference means, objective, seed, 50 steps, step size, momentum, input diversity and independent normalization across the original three proxies. The mask positions are frozen from the original clean 224px canvas and reused on the resize-pad output canvas. The second and third proxies retain all tokens. The archived full-token arm uses the same ten development inputs and validator, InternVL3.5-8B-HF. It produced 7/10 targeted hits.

The diagnostic concerns selection of visual tokens for surrogate pooling. The held-out classifier is evaluated on frozen PNGs without model interventions. Compare per-image gains and regressions against both the random and full-token controls before considering a separate confirmation cohort. Treat all ten-image comparisons as exploratory.

The isolated runtime is under `outputs/kdd2027_noise_method_exploration/token_smoke_8_v1/` on persistent storage. It records per-image attack and inference provenance and reuses completed PNGs on resumption. The worker yields between updates while baseline work is active.

[Related literature](LITERATURE_REVIEW.md) · [Frozen diagnostic](MECHANISM_ANALYSIS.md)

## Completed comparison

| CLIP pooling | Hits on matched smoke | Paired gains versus full | Paired losses versus full |
| --- | ---: | ---: | ---: |
| Full | 7/10 | — | — |
| Random 128 tokens | 8/10 | 1 | 0 |
| Low clean norm, 128 tokens | 8/10 | 1 | 0 |

Both masks gained the same image. Every matched targeted outcome is identical between the two masked conditions. The fixed-count control therefore gives no support for selecting low-norm tokens. The net gain over full pooling is one image and paired exact p is 1.0. This result remains exploratory.

[Per-image outcomes](data/token_smoke_8/summary.json) · [Protocol](data/token_smoke_8/token_protocol.json) · [BF16 validator audit](data/token_smoke_8/validator_bf16.json)
