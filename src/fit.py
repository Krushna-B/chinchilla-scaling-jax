import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import logsumexp, huber

RUN_ROOT = Path(os.environ.get("RUN_ROOT", "chinchilla_runs"))
OUT_DIR = Path(os.environ.get("PLOT_DIR", "figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compact_num(x):
    x = float(x)
    if x >= 1e12:
        return f"{x / 1e12:g}T"
    if x >= 1e9:
        return f"{x / 1e9:g}B"
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}K"
    return f"{x:g}"


def load_csv(path):
    df = pd.read_csv(path)
    for col in [
        "actual_params",
        "active_params",
        "actual_tokens",
        "train_loss",
        "eval_loss",
        "isoflop_budget",
        "actual_flops",
        "flops",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Fit on held-out loss when available, last-batch train loss otherwise.
    df["fit_loss"] = (
        df["eval_loss"].fillna(df["train_loss"])
        if "eval_loss" in df
        else df["train_loss"]
    )

    # A resumed sweep can leave duplicate (model, target) rows from the
    # interrupted session; keep only the newest run of each pair.
    for target_col in ("isoflop_budget", "requested_tokens"):
        if target_col in df.columns:
            df = df.drop_duplicates(
                subset=["model_name", target_col], keep="last"
            ).reset_index(drop=True)

    return df


# Approach 1: loss vs tokens / FLOPs for fixed model sizes
def plot_fixed_N(df, label, out_dir=OUT_DIR):
    for xcol, xlabel, fname in [
        ("actual_tokens", "Training tokens D", f"approach1_loss_vs_tokens_{label}.png"),
        ("flops", "Training FLOPs C", f"approach1_loss_vs_flops_{label}.png"),
    ]:
        plt.figure(figsize=(9, 6))
        for (model_name, params), g in df.groupby(
            ["model_name", "actual_params"], sort=False
        ):
            g = g.sort_values(xcol)
            plt.plot(
                g[xcol],
                g["fit_loss"],
                marker="o",
                label=f"{model_name} ({compact_num(params)} params)",
            )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel(xlabel)
        plt.ylabel("Loss")
        plt.title(
            f"Approach 1 ({label}): Loss vs {xlabel.split()[1]} for Fixed Model Sizes"
        )
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        path = out_dir / fname
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved {path}")


# Approach 2 IsoFLOP profiles
def isoflop_optima(df, window=2):
    rows = []
    for budget, g in df.groupby("isoflop_budget", sort=True):
        g = g.sort_values("actual_params").reset_index(drop=True)
        if len(g) < 3:
            continue
        i_min = int(g["fit_loss"].idxmin())
        if i_min == 0 or i_min == len(g) - 1:
            # Minimum sits on the edge of the sampled N grid: the true valley
            # is not bracketed, and including it biases the N*(C) slope.
            print(f"Skipping C={budget:.0e}: minimum not bracketed by the model sweep")
            continue
        lo = max(0, i_min - window)
        hi = min(len(g), i_min + window + 1)
        g = g.iloc[lo:hi]
        logN = np.log(g["actual_params"].values)
        loss = g["fit_loss"].values

        coeffs = np.polyfit(logN, loss, 2)
        if coeffs[0] <= 0:
            # No interior minimum; fall back to the best measured point.
            best = g.loc[g["fit_loss"].idxmin()]
            N_opt = float(best["actual_params"])
            L_opt = float(best["fit_loss"])
        else:
            logN_opt = -coeffs[1] / (2 * coeffs[0])
            logN_opt = float(np.clip(logN_opt, logN.min(), logN.max()))
            N_opt = float(np.exp(logN_opt))
            L_opt = float(np.polyval(coeffs, logN_opt))

        rows.append(
            {
                "isoflop_budget": float(budget),
                "N_opt": N_opt,
                "D_opt": float(budget / (6 * N_opt)),
                "loss_opt": L_opt,
            }
        )
    return pd.DataFrame(rows)


def plot_isoflop(df, optima, label, out_dir=OUT_DIR):
    plt.figure(figsize=(9, 6))
    for budget, g in df.groupby("isoflop_budget", sort=True):
        g = g.sort_values("actual_params")
        (line,) = plt.plot(
            g["actual_params"],
            g["fit_loss"],
            marker="o",
            label=f"C = {compact_num(budget)}",
        )
        opt = optima[optima["isoflop_budget"] == budget]
        if len(opt):
            plt.plot(
                opt["N_opt"],
                opt["loss_opt"],
                marker="*",
                markersize=15,
                color=line.get_color(),
                linestyle="none",
            )
    plt.xscale("log")
    plt.xlabel("Model parameters N")
    plt.ylabel("Loss")
    plt.title(f"IsoFLOP Profiles ({label})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(title="FLOP budget", fontsize=8)
    plt.tight_layout()
    path = out_dir / f"approach2_isoflop_curves_{label}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def fit_optima_powerlaws(optima):
    """log N* = a log C + b  and  log D* = c log C + d."""
    log_C = np.log(optima["isoflop_budget"])
    a, b = np.polyfit(log_C, np.log(optima["N_opt"]), 1)
    c, d = np.polyfit(log_C, np.log(optima["D_opt"]), 1)
    return {"a": float(a), "b": float(b), "c": float(c), "d": float(d)}


def plot_optima(optima, fits, label, out_dir=OUT_DIR):
    for ycol, exp_key, int_key, ylabel, ref, fname in [
        (
            "N_opt",
            "a",
            "b",
            "Optimal parameters N*",
            0.50,
            f"approach2_optimal_params_vs_flops_{label}.png",
        ),
        (
            "D_opt",
            "c",
            "d",
            "Optimal tokens D*",
            0.50,
            f"approach2_optimal_tokens_vs_flops_{label}.png",
        ),
    ]:
        plt.figure(figsize=(8, 6))
        C = optima["isoflop_budget"].values
        plt.plot(C, optima[ycol], marker="o", linestyle="none", label="measured")
        Cs = np.geomspace(C.min(), C.max(), 100)
        plt.plot(
            Cs,
            np.exp(fits[int_key]) * Cs ** fits[exp_key],
            label=f"fit: C^{fits[exp_key]:.3f}  (Chinchilla: C^{ref})",
        )
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("IsoFLOP budget C")
        plt.ylabel(ylabel)
        plt.title(f"Compute-Optimal {ylabel.split()[1]} ({label})")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        path = out_dir / fname
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved {path}")


# Approach 3: parametric fit  L(N, D) = E + A/N^alpha + B/D^beta
def fit_parametric(df, delta=1e-3):
    N = df["actual_params"].values.astype(float)
    D = df["actual_tokens"].values.astype(float)
    L = df["fit_loss"].values.astype(float)

    keep = (N > 0) & (D > 0) & (L > 0) & np.isfinite(L)
    N, D, L = N[keep], D[keep], L[keep]
    logN, logD, logL = np.log(N), np.log(D), np.log(L)

    def objective(theta):
        a, b, e, alpha, beta = theta
        pred = logsumexp(
            np.stack([a - alpha * logN, b - beta * logD, np.full_like(logN, e)]),
            axis=0,
        )
        r = pred - logL
        return huber(delta, r).sum()

    best = None
    for a0 in np.arange(0, 30, 10):
        for b0 in np.arange(0, 30, 10):
            for e0 in [-1.0, 0.0, 1.0]:
                for alpha0 in [0.2, 0.5, 1.0]:
                    for beta0 in [0.2, 0.5, 1.0]:
                        res = minimize(
                            objective,
                            x0=[a0, b0, e0, alpha0, beta0],
                            method="L-BFGS-B",
                        )
                        if best is None or res.fun < best.fun:
                            best = res

    a, b, e, alpha, beta = best.x
    A, B, E = float(np.exp(a)), float(np.exp(b)), float(np.exp(e))

    # Compute-optimal allocation implied by the fit
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    return {
        "A": A,
        "B": B,
        "E": E,
        "alpha": float(alpha),
        "beta": float(beta),
        "G": float(G),
        "a_exponent_Nopt": float(beta / (alpha + beta)),
        "b_exponent_Dopt": float(alpha / (alpha + beta)),
        "huber_objective": float(best.fun),
        "num_points": int(len(L)),
    }


def plot_parametric_check(df, params, label, out_dir=OUT_DIR):
    N = df["actual_params"].values.astype(float)
    D = df["actual_tokens"].values.astype(float)
    L = df["fit_loss"].values.astype(float)
    pred = (
        params["E"]
        + params["A"] / N ** params["alpha"]
        + params["B"] / D ** params["beta"]
    )

    plt.figure(figsize=(7, 7))
    plt.scatter(L, pred, s=25, alpha=0.7)
    lims = [min(L.min(), pred.min()), max(L.max(), pred.max())]
    plt.plot(lims, lims, "k--", alpha=0.5)
    plt.xlabel("Measured loss")
    plt.ylabel("Predicted loss  E + A/N^α + B/D^β")
    plt.title(
        f"Parametric fit ({label}): "
        f"α={params['alpha']:.3f}, β={params['beta']:.3f}, E={params['E']:.3f}"
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = out_dir / f"approach3_parametric_fit_{label}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# Dense vs MoE comparison
def plot_comparison(optima_by_label, fits_by_label, out_dir=OUT_DIR):
    plt.figure(figsize=(8, 6))
    for label, optima in optima_by_label.items():
        C = optima["isoflop_budget"].values
        (line,) = plt.plot(
            C, optima["N_opt"], marker="o", linestyle="none", label=f"{label} measured"
        )
        fits = fits_by_label.get(label)
        if fits is not None:
            Cs = np.geomspace(C.min(), C.max(), 100)
            plt.plot(
                Cs,
                np.exp(fits["b"]) * Cs ** fits["a"],
                color=line.get_color(),
                label=f"{label} fit: N* ∝ C^{fits['a']:.3f}",
            )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("IsoFLOP budget C")
    plt.ylabel("Optimal parameters N*")
    plt.title("Compute-Optimal Model Size: Dense vs MoE")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = out_dir / "comparison_optimal_params.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    plt.figure(figsize=(8, 6))
    for label, optima in optima_by_label.items():
        plt.plot(optima["isoflop_budget"], optima["loss_opt"], marker="o", label=label)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("IsoFLOP budget C")
    plt.ylabel("Loss at compute-optimal N")
    plt.title("Compute Frontier: Dense vs MoE")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = out_dir / "comparison_loss_frontier.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


# Entry point
def main():
    optima_by_label = {}
    fits_by_label = {}
    summary = []

    for label in ["DenseModel", "SparseModel"]:
        a1_path = RUN_ROOT / f"approach1_fixed_N_{label}.csv"
        a2_path = RUN_ROOT / f"approach2_isoflop_{label}.csv"

        if a1_path.exists():
            plot_fixed_N(load_csv(a1_path), label)

        if not a2_path.exists():
            print(f"Missing {a2_path}, skipping {label}")
            continue

        a2 = load_csv(a2_path)
        optima = isoflop_optima(a2)
        plot_isoflop(a2, optima, label)

        optima_by_label[label] = optima
        if len(optima) >= 3:
            fits = fit_optima_powerlaws(optima)
            plot_optima(optima, fits, label)
            fits_by_label[label] = fits
        else:
            print(
                f"{label}: only {len(optima)} bracketed IsoFLOP optima — "
                "not enough for a power-law fit; reporting the parametric fit only."
            )
            fits = None

        params = fit_parametric(a2)
        plot_parametric_check(a2, params, label)

        row = {
            "model_type": label,
            "isoflop_Nopt_exponent_a": fits["a"] if fits else float("nan"),
            "isoflop_Dopt_exponent_c": fits["c"] if fits else float("nan"),
            **{f"parametric_{k}": v for k, v in params.items()},
        }

        # For MoE, "N" is ambiguous: total params vs params active per token
        # (top-1 routing). Refit L(N, D) with N = active_params for comparison.
        if label == "SparseModel" and "active_params" in a2.columns:
            a2_active = a2.copy()
            a2_active["actual_params"] = a2_active["active_params"]
            params_active = fit_parametric(a2_active)
            row.update({f"parametric_active_{k}": v for k, v in params_active.items()})
            print(
                f"Parametric (active params): "
                f"alpha={params_active['alpha']:.3f} "
                f"beta={params_active['beta']:.3f}  ->  "
                f"N_active* ~ C^{params_active['a_exponent_Nopt']:.3f}"
            )

        summary.append(row)

        print(f"\n=== {label} ===")
        print(
            f"IsoFLOP:    N* ∝ C^{fits['a']:.3f}   D* ∝ C^{fits['c']:.3f}   (Chinchilla: ≈ C^0.5 both)"
            if fits
            else "IsoFLOP:    too few bracketed optima for a power-law fit"
        )
        print(
            f"Parametric: alpha={params['alpha']:.3f} beta={params['beta']:.3f} "
            f"E={params['E']:.3f}  →  N* ∝ C^{params['a_exponent_Nopt']:.3f}\n"
        )

    if len(optima_by_label) > 1:
        plot_comparison(optima_by_label, fits_by_label)

    if summary:
        out = RUN_ROOT / "scaling_fit_summary.csv"
        pd.DataFrame(summary).to_csv(out, index=False)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
