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

The sweep: **205 training runs** (67 dense + 68 MoE IsoFLOP runs, plus 70
fixed-N runs), dense models from 7.6K to 8.8M parameters and MoE models from
14K to 28M total (7.6K–8.8M active), compute budgets from 3×10¹² to 3×10¹⁵
FLOPs. Every run sees fresh TinyStories characters, gets its own cosine
schedule, and is scored on a held-out split.

### The headline: fitted scaling exponents

| | N\* ∝ | D\* ∝ | notes |
|---|---|---|---|
| **Dense**, IsoFLOP valleys | **C^0.756 ± 0.071** | C^0.244 | R² = 0.958, 7 budgets |
| **MoE**, IsoFLOP valleys | **C^0.744 ± 0.081** | C^0.256 | R² = 0.954, 6 budgets |
| Dense, parametric | C^0.567 | C^0.433 | α = 0.260, β = 0.339 |
| MoE, parametric (total N) | C^0.585 | C^0.415 | α = 0.240, β = 0.339 |
| MoE, parametric (active N) | C^0.547 | C^0.453 | α = 0.275, β = 0.332 |
| *Chinchilla paper (70M–16B, BPE)* | *C^0.46–0.49* | *C^0.51–0.54* | *α = 0.34, β = 0.28* |

Three takeaways, including one that doesn't match the paper:

1. **Dense and MoE follow the same law.** The two IsoFLOP exponents agree well
   inside their error bars (0.756 ± 0.071 vs. 0.744 ± 0.081), as do the
   parametric ones. Expressed in *active* parameters the MoE's exponent moves
   only from 0.585 to 0.547 with 4 experts, total and active params differ by
   a near-constant factor across the sweep, which shifts the constant, not the
   slope, so sarsity changes the constant, it does not change the exponent.
2. **This run's compute-optimal split is more parameter-leaning than Chinchilla's.**
   Both IsoFLOP fits land near C^0.75, well above the paper's ~0.5.
   Restricting to the four largest budgets pulls the dense exponent down to C^0.662 ± 0.042, so some of the
   excess *is* likely driven by the noisy small budgets rather than the large scale parmeters counts from 70M to 100B.
3. **The two methods disagree, and the parametric one is the weaker of the
   two here. ** IsoFLOP says ~0.75, parametric says ~0.57 a gap the paper
   didn't have (their approaches 2 and 3 gave 0.49 and 0.46). The reason is
   that the parametric exponent depends on the irreducible-loss term E, which
   our data cannot constrain:

   | E fixed at | 0.0 | 0.2 | 0.4 | 0.6 | 0.7 |
   |---|---|---|---|---|---|
   | Dense N\* ∝ | C^0.567 | C^0.555 | C^0.521 | C^0.483 | C^0.468 |

### IsoFLOP profiles (Approach 2)

Each curve is one compute budget and each point is a full training run at
D = C/6N; stars are the fitted valley minima:

![IsoFLOP profiles, dense](figures/approach2_isoflop_curves_DenseModel.png)
![IsoFLOP profiles, MoE](figures/approach2_isoflop_curves_SparseModel.png)


![Compute-optimal N, dense](figures/approach2_optimal_params_vs_flops_DenseModel.png)
![Compute-optimal N, MoE](figures/approach2_optimal_params_vs_flops_SparseModel.png)

### Parametric fit (Approach 3)

Huber fit (δ=10⁻³) of log L against logsumexp(a − α log N, b − β log D, e),
grid of 81 initializations, following the paper's Appendix D.2:

![Parametric fit check, dense](figures/approach3_parametric_fit_DenseModel.png)

The fit tracks the measurements closely, but as the table above shows, **α and β are not independently
identified**: E, α and β trade off against each other, and since our loss
range never approaches the text's true entropy, E is free to collapse to zero
and drag the exponents with it. 

### Fixed model size, varying tokens (Approach 1)

![Loss vs tokens, dense](figures/approach1_loss_vs_tokens_DenseModel.png)

This is the classic picture each model follows a clean power-law descent in D until
it approaches its capacity floor.

### Dense vs MoE

![Compute-optimal N, dense vs MoE](figures/comparison_optimal_params.png)

The two fitted lines are near-parallel **0.756 ± 0.071 against 0.744 ± 0.081**
and offset by a roughly constant factor. That is the central result of the
comparisonn: sparsity moves the *constant* in N\*(C), not the *exponent*.

![Compute frontier](figures/comparison_loss_frontier.png)


### Some Limitations in my Training Runs

- **A single learning rate (3×10⁻⁴) is used for every model**, from 6K to 28M
  parameters. Chinchilla tuned the LR per model size. 
- **Character-level tokens.** The dataset and token's used a character level tokens 
carrying way less information then a BPE token. Additionally, using TinyStories
is rather simply and contains liekly less entropy than modern text.
- **Single seed per configuration.** The scatter in the optima is measured
  across budgets, not across repeats, so run-to-run variance is unaccounted for.

## Related

Working on the MoE's expert MLP I built on this project with engineering a kernel for 
the `jax.lax.ragged_dot` pair materializes the (tokens × mlp_dim) hidden
activation in HBM, so I wrote a fused Pallas kernel that streams it on-chip
instead. That lives in its own repo:
[pallas-moe-kernel](https://github.com/KrushnaBhanushali/pallas-moe-kernel).
