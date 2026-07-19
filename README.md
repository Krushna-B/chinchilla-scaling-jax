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

*(pending sweep completion)*

## Related

From this project I worked on a Pallas kernel to improve the  of the MoE `jax.lax.ragged_dot` which is seen
in this repo including the kernel implementation, benchmarking, and profiling.
 