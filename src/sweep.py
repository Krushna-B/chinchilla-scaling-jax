import os
import csv
import time
from pathlib import Path

import jax.numpy as jnp
from flax import nnx

from src.model import DenseModel
from src.MoE import SparseModel
from src.train import (
    steps_from_tokens,
    tokens_from_steps,
    flops_from_tokens,
    count_params,
    train,
    evaluate,
)

RUN_ROOT = Path(os.environ.get("RUN_ROOT", "chinchilla_runs"))
RUN_ROOT.mkdir(parents=True, exist_ok=True)

BASE_MODEL_PARAMS = {
    "vocab_size": 14,
    "seq_len": 13,
    "dtype": jnp.float32,
    "dropout": 0.0,
    "norm_type": "rmsnorm",
    "activation": "gelu",
    "experts": 4,
    "top_k": 1,
}
BASE_TRAINING_PARAMS = {
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "warmup_frac": 0.03,
    "batch_size": 128,
    "log_every": 50,
    "seed": 1337,
    "grad_clip": 1.0,
}
MIN_STEPS = 20

# Token limits
TEXT_TRAINING_PARAMS = dict(BASE_TRAINING_PARAMS, batch_size=64, log_every=100)
TEXT_ISO_FLOP_BUDGETS = [3e12, 1e13, 3e13, 1e14, 3e14, 1e15, 3e15]
TEXT_TOKEN_CHECKPOINTS = [1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000]
# 1e9 (up from 4e8) so the small models still appear at the two largest
# budgets; without them those IsoFLOP valleys end at the grid edge and
# cannot be used for the N*(C) fit.
TEXT_MAX_TOKENS_PER_MODEL = 1_000_000_000

# Denser model grid roughly 2x params each run.
# S00A/S00B sit below S01 so the low-budget valleys are bracketed for the
# MoE, whose compute-optimal total-N is smaller than dense at equal C
# (C = 6*N_total*D charges all experts while top-1 routing uses one).
TEXT_MODEL_SWEEP = [
    {
        "name": "S00A",
        "layers": 1,
        "d_model": 16,
        "query_heads": 2,
        "kv_heads": 1,
        "mlp_dim": 64,
    },
    {
        "name": "S00B",
        "layers": 1,
        "d_model": 24,
        "query_heads": 2,
        "kv_heads": 1,
        "mlp_dim": 96,
    },
    {
        "name": "S01",
        "layers": 1,
        "d_model": 32,
        "query_heads": 2,
        "kv_heads": 1,
        "mlp_dim": 128,
    },
    {
        "name": "S02",
        "layers": 2,
        "d_model": 32,
        "query_heads": 2,
        "kv_heads": 1,
        "mlp_dim": 128,
    },
    {
        "name": "S03",
        "layers": 2,
        "d_model": 48,
        "query_heads": 2,
        "kv_heads": 1,
        "mlp_dim": 192,
    },
    {
        "name": "S04",
        "layers": 2,
        "d_model": 64,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 256,
    },
    {
        "name": "S05",
        "layers": 4,
        "d_model": 64,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 256,
    },
    {
        "name": "S06",
        "layers": 4,
        "d_model": 96,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 384,
    },
    {
        "name": "S07",
        "layers": 4,
        "d_model": 128,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 512,
    },
    {
        "name": "S08",
        "layers": 6,
        "d_model": 128,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 512,
    },
    {
        "name": "S09",
        "layers": 8,
        "d_model": 160,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 640,
    },
    {
        "name": "S10",
        "layers": 10,
        "d_model": 192,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 768,
    },
    {
        "name": "S11",
        "layers": 12,
        "d_model": 256,
        "query_heads": 4,
        "kv_heads": 2,
        "mlp_dim": 1024,
    },
]


def build_model_config(sweep_cfg, data=None):
    cfg = dict(BASE_MODEL_PARAMS)
    cfg.update(
        {
            "layers": sweep_cfg["layers"],
            "d_model": sweep_cfg["d_model"],
            "query_heads": sweep_cfg["query_heads"],
            "kv_heads": sweep_cfg["kv_heads"],
            "mlp_dim": sweep_cfg["mlp_dim"],
            "head_dim": sweep_cfg["d_model"] // sweep_cfg["query_heads"],
        }
    )

    if data is not None:
        cfg["vocab_size"] = int(getattr(data, "vocab_size", cfg["vocab_size"]))
        cfg["seq_len"] = int(data.seq_len)

    assert cfg["d_model"] % cfg["query_heads"] == 0
    assert cfg["head_dim"] % 2 == 0, "RoPE head_dim must be even"

    return cfg


def active_params(model, config):
    """For MoE setup is that token's use top-1 expert, so this shows active params.
    For DenseModel this is equal to the same as total number of params"""
    total = count_params(model)
    if isinstance(model, SparseModel):
        experts = int(config["experts"])
        top_k = int(config.get("top_k", 1))
        per_expert = int(config["d_model"]) * int(config["mlp_dim"]) * 2
        total = total - int(config["layers"]) * per_expert * (experts - top_k)
    return total


# CSV output
APPROACH1_FIELDS = [
    "run_id",
    "model_type",
    "model_name",
    "actual_params",
    "active_params",
    "requested_tokens",
    "actual_tokens",
    "step",
    "flops",
    "train_loss",
    "train_token_accuracy",
    "train_sequence_accuracy",
    "eval_loss",
    "eval_token_accuracy",
    "eval_sequence_accuracy",
    "learning_rate",
    "layers",
    "d_model",
    "query_heads",
    "kv_heads",
    "mlp_dim",
]

APPROACH2_FIELDS = [
    "approach",
    "run_id",
    "model_type",
    "model_name",
    "actual_params",
    "active_params",
    "isoflop_budget",
    "target_tokens",
    "actual_tokens",
    "step",
    "actual_flops",
    "train_loss",
    "train_token_accuracy",
    "train_sequence_accuracy",
    "eval_loss",
    "eval_token_accuracy",
    "eval_sequence_accuracy",
    "learning_rate",
    "layers",
    "d_model",
    "query_heads",
    "kv_heads",
    "mlp_dim",
]


def append_row_to_csv(row, csv_path, fieldnames=APPROACH1_FIELDS):
    file_exists = Path(csv_path).exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# IsoFLOP target selection
def get_isoflop_token_targets(
    actual_params,
    data,
    training_params,
    isoflop_budgets,
    min_steps=20,
    max_tokens_per_model=10_000_000,
):
    targets = []

    for C in isoflop_budgets:
        target_tokens = C / (6 * actual_params)

        step = steps_from_tokens(
            target_tokens=target_tokens,
            data=data,
            training_params=training_params,
        )

        actual_tokens = tokens_from_steps(
            step,
            data,
            training_params,
        )

        actual_flops = flops_from_tokens(
            actual_params,
            actual_tokens,
        )

        if step < min_steps:
            print(f"Skipping C={C:.2e} for N={actual_params:,}: only {step} steps")
            continue

        if actual_tokens > max_tokens_per_model:
            print(
                f"Skipping C={C:.2e} for N={actual_params:,}: "
                f"needs {actual_tokens:,} tokens"
            )
            continue

        targets.append(
            {
                "isoflop_budget": float(C),
                "target_tokens": float(target_tokens),
                "step": int(step),
                "actual_tokens": int(actual_tokens),
                "actual_flops": float(actual_flops),
            }
        )

    targets = sorted(targets, key=lambda r: r["step"])
    return targets


def completed_keys(csv_path, key_columns):
    """Keys of runs already in the CSV, so an interrupted sweep can resume:
    finished runs are skipped and only missing (model, target) pairs train."""
    if not Path(csv_path).exists():
        return set()
    done = set()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            done.add(tuple(row[c] for c in key_columns))
    return done


# Run Sweep
def run_fixed_N_fresh(
    train_data,
    model_sweep=TEXT_MODEL_SWEEP,
    token_checkpoints=TEXT_TOKEN_CHECKPOINTS,
    training_params=TEXT_TRAINING_PARAMS,
    model_cls=DenseModel,
    run_root=RUN_ROOT,
    csv_path=None,
):
    if csv_path is None:
        csv_path = Path(run_root) / f"approach1_fixed_N_{model_cls.__name__}.csv"

    done = completed_keys(csv_path, ("model_name", "requested_tokens"))
    if done:
        print(f"Resuming: {len(done)} fixed-N runs already in {csv_path}")

    all_rows = []

    for model_sweep_cfg in model_sweep:
        config = build_model_config(model_sweep_cfg, data=train_data)

        for target_tokens in token_checkpoints:
            if (model_sweep_cfg["name"], str(int(target_tokens))) in done:
                print(
                    f"Skipping {model_sweep_cfg['name']} D={target_tokens:,}: already done"
                )
                continue

            run_id = (
                f"approach1_{model_cls.__name__}_{model_sweep_cfg['name']}"
                f"_D{int(target_tokens):d}_{time.strftime('%Y%m%d_%H%M%S')}"
            )

            model, optimizer, history, run_dir = train(
                data=train_data,
                config=config,
                training_params=training_params,
                target_tokens=target_tokens,
                run_name=run_id,
                model_name=model_sweep_cfg["name"],
                model_cls=model_cls,
                run_root=run_root,
            )

            actual_params = count_params(model)
            actual_tokens = history["tokens_seen"][-1]
            step = history["step"][-1]

            eval_metrics = evaluate(
                model,
                train_data,
                batch_size=training_params["batch_size"],
            )

            row = {
                "run_id": run_id,
                "model_type": model_cls.__name__,
                "model_name": model_sweep_cfg["name"],
                "actual_params": int(actual_params),
                "active_params": int(active_params(model, config)),
                "requested_tokens": int(target_tokens),
                "actual_tokens": int(actual_tokens),
                "step": int(step),
                "flops": flops_from_tokens(actual_params, actual_tokens),
                "train_loss": float(history["loss"][-1]),
                "train_token_accuracy": float(history["token_accuracy"][-1]),
                "train_sequence_accuracy": float(history["sequence_accuracy"][-1]),
                "eval_loss": eval_metrics["loss"],
                "eval_token_accuracy": eval_metrics["token_accuracy"],
                "eval_sequence_accuracy": eval_metrics["sequence_accuracy"],
                "learning_rate": float(history["learning_rate"][-1]),
                "layers": int(model_sweep_cfg["layers"]),
                "d_model": int(model_sweep_cfg["d_model"]),
                "query_heads": int(model_sweep_cfg["query_heads"]),
                "kv_heads": int(model_sweep_cfg["kv_heads"]),
                "mlp_dim": int(model_sweep_cfg["mlp_dim"]),
            }

            all_rows.append(row)
            append_row_to_csv(row, csv_path=csv_path)

            print("-" * 100)
            print(
                f"DONE | {model_cls.__name__} {model_sweep_cfg['name']} | "
                f"N {actual_params:,} | D {actual_tokens:,} | "
                f"eval loss {row['eval_loss']:.4f}"
            )
            print("-" * 100)

    return all_rows


def run_isoflop_fresh(
    train_data,
    model_sweep=TEXT_MODEL_SWEEP,
    isoflop_budgets=TEXT_ISO_FLOP_BUDGETS,
    training_params=TEXT_TRAINING_PARAMS,
    model_cls=DenseModel,
    run_root=RUN_ROOT,
    csv_path=None,
    min_steps=MIN_STEPS,
    max_tokens_per_model=TEXT_MAX_TOKENS_PER_MODEL,
):
    if csv_path is None:
        csv_path = Path(run_root) / f"approach2_isoflop_{model_cls.__name__}.csv"

    done = completed_keys(csv_path, ("model_name", "isoflop_budget"))
    if done:
        print(f"Resuming: {len(done)} isoflop runs already in {csv_path}")

    all_rows = []

    for model_sweep_cfg in model_sweep:
        config = build_model_config(model_sweep_cfg, data=train_data)

        temp_model = model_cls(
            config=config,
            rngs=nnx.Rngs(training_params["seed"]),
        )
        actual_params = count_params(temp_model)
        n_active = active_params(temp_model, config)
        del temp_model

        targets = get_isoflop_token_targets(
            actual_params=actual_params,
            data=train_data,
            training_params=training_params,
            isoflop_budgets=isoflop_budgets,
            min_steps=min_steps,
            max_tokens_per_model=max_tokens_per_model,
        )

        if len(targets) == 0:
            print(f"Skipping {model_sweep_cfg['name']}: no valid IsoFLOP targets.")
            continue

        for target in targets:
            if (model_sweep_cfg["name"], str(float(target["isoflop_budget"]))) in done:
                print(
                    f"Skipping {model_sweep_cfg['name']} "
                    f"C={target['isoflop_budget']:.0e}: already done"
                )
                continue

            run_id = (
                f"approach2_{model_cls.__name__}_{model_sweep_cfg['name']}"
                f"_C{target['isoflop_budget']:.0e}_{time.strftime('%Y%m%d_%H%M%S')}"
            )

            model, optimizer, history, run_dir = train(
                data=train_data,
                config=config,
                training_params=training_params,
                target_tokens=target["actual_tokens"],
                run_name=run_id,
                model_name=model_sweep_cfg["name"],
                model_cls=model_cls,
                run_root=run_root,
            )

            eval_metrics = evaluate(
                model,
                train_data,
                batch_size=training_params["batch_size"],
            )

            row = {
                "approach": "isoflop_profiles",
                "run_id": run_id,
                "model_type": model_cls.__name__,
                "model_name": model_sweep_cfg["name"],
                "actual_params": int(actual_params),
                "active_params": int(n_active),
                "isoflop_budget": float(target["isoflop_budget"]),
                "target_tokens": float(target["target_tokens"]),
                "actual_tokens": int(history["tokens_seen"][-1]),
                "step": int(history["step"][-1]),
                "actual_flops": flops_from_tokens(
                    actual_params, history["tokens_seen"][-1]
                ),
                "train_loss": float(history["loss"][-1]),
                "train_token_accuracy": float(history["token_accuracy"][-1]),
                "train_sequence_accuracy": float(history["sequence_accuracy"][-1]),
                "eval_loss": eval_metrics["loss"],
                "eval_token_accuracy": eval_metrics["token_accuracy"],
                "eval_sequence_accuracy": eval_metrics["sequence_accuracy"],
                "learning_rate": float(history["learning_rate"][-1]),
                "layers": int(model_sweep_cfg["layers"]),
                "d_model": int(model_sweep_cfg["d_model"]),
                "query_heads": int(model_sweep_cfg["query_heads"]),
                "kv_heads": int(model_sweep_cfg["kv_heads"]),
                "mlp_dim": int(model_sweep_cfg["mlp_dim"]),
            }

            all_rows.append(row)
            append_row_to_csv(row, csv_path=csv_path, fieldnames=APPROACH2_FIELDS)

            print("-" * 100)
            print(
                f"SAVED ISOFLOP | {model_cls.__name__} {model_sweep_cfg['name']} | "
                f"C target {target['isoflop_budget']:.2e} | "
                f"N {actual_params:,} | "
                f"D {row['actual_tokens']:,} | "
                f"eval loss {row['eval_loss']:.4f}"
            )
            print("-" * 100)

    return all_rows
