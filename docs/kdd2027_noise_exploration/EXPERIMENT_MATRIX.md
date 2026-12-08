# Research directions

The 19 rows include 18 measured or reused conditions and one unexecuted comparison. Identity is the common control. All proposed changes to image generation remain separate from this exploratory matrix.

| ID | Research direction | Literature | Scientific hypothesis | Status |
|---|---|---|---|---|
| R00 | Uniform reference | DI and FDA | Anchors the paired readouts | COMPLETE |
| V01 | Resize-pad | DI | Clean stability differs from perturbation stability | COMPLETE |
| V02 | Horizontal flip | GLEAM | Geometric invariance can hide loss of spatial evidence | COMPLETE |
| V03 | Brightness change | IAU-FOA | Small illumination variation preserves the displacement | COMPLETE |
| V04 | Resolution change | SI and Fourier robustness | Spatial low-pass changes the displacement | COMPLETE |
| F01 | Cross-model topology | CKA and MPCAttack | Image-to-image relations align across proxies after perturbation | COMPLETE |
| L01 | Local object identity | FOA and DINOv2 | Projected ROI proximity can increase without target fact | REUSED |
| L02 | Source versus target position | CRAFT and FOA | A relative position gap can improve by eroding source evidence | REUSED |
| L03 | Whole-image relation phrase | V-Attack | A positive surrogate phrase margin may not ground the direction | REUSED |
| O01 | Optimization trajectory | Variance tuning | Proxy convergence may coexist with poor semantic evidence | COMPLETE |
| O02 | Source and target endpoints | FDA | Pull and push contribute asymmetrically | COMPLETE |
| E01 | Gradient compatibility | AdaEA and CWA | Equal averaging may combine nearly orthogonal updates | COMPLETE |
| E02 | Matched pair complementarity | SEA and MPCAttack | An additional unit may improve or remove hits | COMPLETE |
| P01 | Neighborhood bank halves | M-Attack-V2 | Target center reproducibility may coexist with source similarity | COMPLETE |
| P02 | Original question evidence | CRAFT and V-Attack | Scene reference may omit the question premise | REUSED |
| N01 | Spatial perturbation distribution | Fourier robustness | Outer-band energy is associated with response changes | COMPLETE |
| N02 | Spectral perturbation distribution | SSA | High-band energy can differ between hits and misses | COMPLETE |
| B01 | Reduced amplitude | Fourier robustness | Amplitude sensitivity differs within a fixed perturbation | COMPLETE |
| B02 | Direct reduced-budget optimization | Uniform reference | Optimization could adapt to tighter radius | NOT_RUN |

[Condition-level controls, costs, measurements and decisions](data/conditions.csv) · [Primary literature](LITERATURE_REVIEW.md)
