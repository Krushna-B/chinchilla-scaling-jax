# Deriving Chinchilla Scaling Laws from Scratch and comparing differences between Dense and Sparse Models(JAX / Flax NNX)

This is a small-scale empirical reproduction of the compute-optimal scaling laws from
[Hoffmann et al. 2022 ("Chinchilla")](https://arxiv.org/abs/2203.15556), using
transformers from 10K to 10M parameters trained on character-level TinyStories
for both a **dense** model and a **sparse MoE** model.

> Goal is to the learn applications of Jax, architecture of LLMs, and understanding pretraining

## What's here

| File | Contents |
|---|---|
| `src/model.py` | Dense transformer: GQA attention, RoPE, RMSNorm (Flax NNX) |
| `src/MoE.py` | Sparse MoE variant: top-1 router, expert MLPs via `jax.lax.ragged_dot` |
| `src/data.py` | Char-level TinyStories dataset (+ the original addition-task dataset) |
| `src/train.py` | Training loop, per-run cosine schedule, eval helpers |
| `src/sweep.py` | IsoFLOP-profile and fixed-N sweep drivers, CSV logging |
| `src/fit.py` | IsoFLOP valley fits + parametric Huber fit of L(N, D), all figures |
| `notebooks/run_sweep_colab.ipynb` | Runs the full GPU sweep on Colab, writes CSVs to Drive |

## Methodology

Three approaches from the paper:

1. **Fixed N, vary D** — loss curves for fixed model sizes across token budgets.
2. **IsoFLOP profiles** — for each compute budget C, train a range of model
   sizes with D = C/6N and find the loss valley; fit N*(C) ∝ C^a.
3. **Parametric fit** — fit L(N, D) = E + A/N^α + B/D^β to all runs with a
   Huber loss in log space (paper, Appendix D.2).

## Reproduce

```bash
pip install -r requirements.txt
# 1. Run notebooks/run_sweep_colab.ipynb on a Colab GPU (writes CSVs to Drive)
# 2. Copy the four CSVs into chinchilla_runs/
python src/fit.py   # writes all figures to figures/
```

## Results

The sweep: **112 training runs** (55 dense + 57 MoE IsoFLOP runs, plus 60 fixed-N
runs), models from ~20K to ~9M parameters, compute budgets from 3×10¹² to
3×10¹⁵ FLOPs, every run trained on fresh TinyStories characters with its own
cosine schedule, losses measured on a held-out split.

### The headline: fitted scaling exponents

| | α (params) | β (data) | N\* ∝ | D\* ∝ | tokens/param at C=10¹⁵ |
|---|---|---|---|---|---|
| **Dense** (parametric) | 0.253 | 0.351 | C^0.58 | C^0.42 | ~150 |
| **MoE, total params** (parametric) | 0.247 | 0.350 | C^0.59 | C^0.41 | ~144 |
| **MoE, active params** (parametric) | 0.276 | 0.348 | C^0.56 | C^0.44 | ~295 |
| Dense (IsoFLOP valleys) | — | — | C^0.80 | C^0.20 | — |
| *Chinchilla paper (70M–16B, BPE)* | *0.34* | *0.28* | *C^0.46–0.49* | *C^0.51–0.54* | *~20* |

Three takeaways:

1. **The Chinchilla functional form holds three orders of magnitude below the
   paper's scale.** The parametric fit L(N, D) = E + A/N^α + B/D^β explains
   54–57 runs per family with a Huber objective of ~0.003 in log space —
   the predicted-vs-measured scatter sits tight on the diagonal.
2. **Compute splits close to evenly between N and D**, as in the paper: our
   N\* exponent is 0.56–0.59 vs. the paper's ~0.5. Our optimum is somewhat more
   parameter-leaning, and our tokens-per-param ratio (~150 char tokens/param)
   is far above Chinchilla's ~20 — consistent with character-level tokens
   carrying less information per token than BPE tokens.
3. **Measured in *active* parameters, the MoE obeys nearly the same law as the
   dense model** (C^0.56 vs C^0.58, α 0.28 vs 0.25). Measured in *total*
   parameters it also matches — because with 4 experts, total and active params
   differ by a roughly constant factor across our sweep, which shifts the
   constant G, not the exponent.

### IsoFLOP profiles (Approach 2)

Each curve is one compute budget; each point is a full training run at
D = C/6N; stars are the fitted valley minima:

![IsoFLOP profiles, dense](figures/approach2_isoflop_curves_DenseModel.png)
![IsoFLOP profiles, MoE](figures/approach2_isoflop_curves_SparseModel.png)

The valley bottoms are **flat**: near the optimum, a decade of model size moves
the loss by only ~1–2%. That flatness is why the valley-based N\*(C) fit
(C^0.80, from the 5 dense budgets with an interior minimum) is noisier than the
parametric fit — with 11 model sizes per budget, small loss noise moves the
estimated valley a lot. It's also why the paper fits all three approaches; we
treat the parametric fit as the primary estimate for the same reason. For the
MoE, only 2 budgets bracket their minimum inside our model grid (the extra
expert parameters shift every config toward larger total-N), so no valley fit
is reported.

![Compute-optimal N, dense](figures/approach2_optimal_params_vs_flops_DenseModel.png)

### Parametric fit (Approach 3)

Huber fit (δ=10⁻³) of log L against logsumexp(a − α log N, b − β log D, e),
grid of 81 initializations, following the paper's Appendix D.2:

![Parametric fit check, dense](figures/approach3_parametric_fit_DenseModel.png)

One honest caveat: the fitted irreducible loss **E ≈ 0 is not meaningful**.
Our losses (0.75–3.1) are far above the true entropy of TinyStories text,
so the asymptote is unidentifiable at this scale and the optimizer pushes it
to zero; α and β are stable regardless of E's value.

### Fixed model size, varying tokens (Approach 1)

![Loss vs tokens, dense](figures/approach1_loss_vs_tokens_DenseModel.png)

The classic picture: each model follows a clean power-law descent in D until
it approaches its capacity floor, and bigger models peel off the shared
envelope later. Every point is a separate run with a schedule decayed to that
token budget — using intermediate checkpoints of one long run instead (as an
earlier version of this project did) systematically inflates the small-D
points, which was one source of the original inaccurate fit.

### Dense vs MoE

![Compute frontier](figures/comparison_loss_frontier.png)

At equal C = 6·N_total·D the dense frontier sits below the MoE's — but this
accounting **charges the MoE for all 4 experts while only 1 is active per
token**. Per FLOP actually executed, the MoE's effective compute is ~2–3×
smaller than charged here, which moves its frontier onto (or past) the dense
one. The cleanest statement supported by our data: **MoE and dense models
follow the same functional scaling law, with the MoE's law expressed most
naturally in active parameters** — total parameters act as a constant-factor
shift, exactly the "N is ambiguous for MoE" subtlety the fit quantifies.

### What made the fits accurate

The earlier version of this experiment (addition task, single-schedule
checkpoints, argmin valleys) produced badly biased exponents. The corrections,
each validated on synthetic data with known α, β before the real run:

1. Fresh tokens every batch (repetition breaks the meaning of D);
2. One LR schedule per run, decayed to that run's length;
3. Held-out loss averaged over batches, not a single train batch;
4. ~2× model-size grid so each valley is bracketed, with unbracketed
   budgets excluded and a windowed parabola for the valley fit;
5. Fitting the parametric form to all runs, not just valley points.

On synthetic data the pipeline recovers α to ±0.01 and β to ±0.02.

## Related

Working on the MoE's expert MLP led me down a kernel-engineering rabbit hole:
the `jax.lax.ragged_dot` pair materializes the (tokens × mlp_dim) hidden
activation in HBM, so I wrote a fused Pallas kernel that streams it on-chip
instead — with a correctness harness, a benchmark sweep against XLA, and a
memory-traffic/roofline analysis. That lives in its own repo:
[pallas-moe-kernel](https://github.com/KrushnaBhanushali/pallas-moe-kernel).
