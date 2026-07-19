import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from src.model import DenseModel


# Flop and Token Helpers
def tokens_per_step(data, training_params):
    return training_params["batch_size"] * data.seq_len


def steps_from_tokens(target_tokens, data, training_params):
    tps = tokens_per_step(data, training_params)
    return int(np.ceil(target_tokens / tps))


def tokens_from_steps(steps, data, training_params):
    return int(steps * tokens_per_step(data, training_params))


def flops_from_tokens(num_params, tokens):
    return float(6 * num_params * tokens)


def steps_from_flops(target_flops, num_params, data, training_params):
    target_tokens = target_flops / (6 * num_params)
    return steps_from_tokens(target_tokens, data, training_params)


def count_params(model):
    _, params = nnx.split(model, nnx.Param)
    leaves = jax.tree_util.tree_leaves(params)

    total = 0
    for leaf in leaves:
        arr = leaf.value if hasattr(leaf, "value") else leaf
        if hasattr(arr, "size"):
            total += int(arr.size)

    return total


def create_optimizer(training_params, num_steps):
    warmup_steps = max(1, int(training_params["warmup_frac"] * num_steps))

    schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=training_params["learning_rate"],
        warmup_steps=warmup_steps,
        decay_steps=num_steps,
        end_value=0.0,
    )

    optimizer = optax.chain(
        optax.clip_by_global_norm(training_params.get("grad_clip", 1.0)),
        optax.adamw(
            learning_rate=schedule,
            weight_decay=training_params["weight_decay"],
        ),
    )

    return optimizer, schedule


def create_model_and_optimizer(
    config, training_params, num_steps, model_cls=DenseModel
):
    model = model_cls(
        config=config,
        rngs=nnx.Rngs(training_params["seed"]),
    )

    actual_params = count_params(model)

    tx, schedule = create_optimizer(
        training_params=training_params,
        num_steps=num_steps,
    )

    optimizer = nnx.Optimizer(
        model,
        tx,
        wrt=nnx.Param,
    )

    return model, optimizer, schedule, actual_params


# Define Loss function for jax
def loss_fn(model, batch, rngs=None, training=True):
    x = batch["x"]
    y = batch["y"]
    mask = batch["mask"]

    logits = model(
        x,
        deterministic=not training,
        rngs=rngs,
    )

    per_token_loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits, labels=y
    )
    masked_loss = mask * per_token_loss
    loss = jnp.sum(masked_loss) / jnp.maximum(jnp.sum(mask), 1.0)

    preds = jnp.argmax(logits, axis=-1)

    token_accuracy = ((preds == y) * mask).sum() / jnp.maximum(mask.sum(), 1.0)

    sequence_correct = jnp.all((preds == y) | (mask == 0), axis=-1)
    sequence_accuracy = sequence_correct.mean()

    metrics = {
        "loss": loss,
        "token_accuracy": token_accuracy,
        "sequence_accuracy": sequence_accuracy,
    }

    return loss, metrics


@nnx.jit  # Compiles code rather than passing into mathematical operations rather than interpreting
def train_step(model, optimizer, batch, rngs):
    grad_fn = nnx.value_and_grad(
        loss_fn,
        has_aux=True,
    )

    (loss, metrics), grads = grad_fn(
        model,
        batch,
        rngs,
        True,
    )

    optimizer.update(model, grads)

    return metrics


@nnx.jit
def eval_step(model, batch):
    loss, metrics = loss_fn(
        model,
        batch,
        rngs=None,
        training=False,
    )

    return metrics


def train(
    data,
    config,
    training_params,
    target_tokens=None,
    target_flops=None,
    run_name=None,
    model_name=None,
    model_cls=DenseModel,
    run_root=Path("runs"),
):
    if target_tokens is None and target_flops is None:
        raise ValueError("You must pass either target_tokens or target_flops.")

    if run_name is None:
        run_name = time.strftime("run_%Y%m%d_%H%M%S")

    if model_name is not None:
        run_name = f"{model_name}_{run_name}"

    run_dir = Path(run_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    temp_model = model_cls(
        config=config,
        rngs=nnx.Rngs(training_params["seed"]),
    )
    actual_params = count_params(temp_model)
    del temp_model

    if target_flops is not None:
        num_steps = steps_from_flops(
            target_flops=target_flops,
            num_params=actual_params,
            data=data,
            training_params=training_params,
        )
        target_tokens_est = target_flops / (6 * actual_params)
    else:
        num_steps = steps_from_tokens(
            target_tokens=target_tokens,
            data=data,
            training_params=training_params,
        )
        target_tokens_est = target_tokens

    model, optimizer, schedule, actual_params = create_model_and_optimizer(
        config=config,
        training_params=training_params,
        num_steps=num_steps,
        model_cls=model_cls,
    )

    actual_tokens_target = tokens_from_steps(
        num_steps,
        data,
        training_params,
    )
    actual_flops_target = flops_from_tokens(
        actual_params,
        actual_tokens_target,
    )

    history = {
        "step": [],
        "tokens_seen": [],
        "flops": [],
        "loss": [],
        "token_accuracy": [],
        "sequence_accuracy": [],
        "learning_rate": [],
    }

    run_info = {
        "run_name": run_name,
        "model_name": model_name,
        "model_cls": model_cls.__name__,
        "actual_params": actual_params,
        "requested_target_tokens": None
        if target_tokens is None
        else int(target_tokens),
        "requested_target_flops": None if target_flops is None else float(target_flops),
        "estimated_target_tokens_from_flops": float(target_tokens_est),
        "actual_steps": int(num_steps),
        "actual_tokens": int(actual_tokens_target),
        "actual_flops": float(actual_flops_target),
        "tokens_per_step": int(tokens_per_step(data, training_params)),
        "model_config": {k: str(v) for k, v in config.items()},
        "training_params": training_params,
        "data_stats": data.stats(),
    }

    with open(run_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2)

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(history, f, indent=2)

    rngs = nnx.Rngs(training_params["seed"])

    for step in range(1, num_steps + 1):
        batch = data.next_batch(training_params["batch_size"])

        metrics = train_step(
            model,
            optimizer,
            batch,
            rngs,
        )

        if step % training_params["log_every"] == 0 or step == num_steps:
            tokens_seen = tokens_from_steps(step, data, training_params)
            flops_seen = flops_from_tokens(actual_params, tokens_seen)

            loss = float(metrics["loss"])
            token_acc = float(metrics["token_accuracy"])
            seq_acc = float(metrics["sequence_accuracy"])
            lr = float(schedule(step))

            print(
                f"step {step:6d}/{num_steps} | "
                f"D {tokens_seen:,} | "
                f"C {flops_seen:.2e} | "
                f"loss {loss:.4f} | "
                f"token_acc {token_acc:.4f} | "
                f"seq_acc {seq_acc:.4f} | "
                f"lr {lr:.2e}"
            )

            history["step"].append(int(step))
            history["tokens_seen"].append(int(tokens_seen))
            history["flops"].append(float(flops_seen))
            history["loss"].append(loss)
            history["token_accuracy"].append(token_acc)
            history["sequence_accuracy"].append(seq_acc)
            history["learning_rate"].append(lr)

            with open(run_dir / "metrics.json", "w") as f:
                json.dump(history, f, indent=2)

    return model, optimizer, history, run_dir


def evaluate(model, data, batch_size, num_batches=8):
    """Average eval_step over several held-out batches (val split when the
    dataset has one) so the recorded loss is not a single noisy train batch."""
    losses, tok_accs, seq_accs = [], [], []
    for i in range(num_batches):
        if hasattr(data, "val_batch"):
            batch = data.val_batch(batch_size, seed=i)
        else:
            batch = data.next_batch(batch_size)
        metrics = eval_step(model, batch)
        losses.append(float(metrics["loss"]))
        tok_accs.append(float(metrics["token_accuracy"]))
        seq_accs.append(float(metrics["sequence_accuracy"]))
    return {
        "loss": float(np.mean(losses)),
        "token_accuracy": float(np.mean(tok_accs)),
        "sequence_accuracy": float(np.mean(seq_accs)),
    }


def generate_addition(model, tokenizer, a, b, max_new_tokens=10):
    prompt = f"{a}+{b}="
    toks = tokenizer.encode(prompt).tolist()

    for _ in range(max_new_tokens):
        x = jnp.array([toks], dtype=jnp.int32)

        logits = model(
            x,
            deterministic=True,
        )

        next_token_logits = logits[0, -1]
        next_token = int(jnp.argmax(next_token_logits))

        toks.append(next_token)

        if next_token == tokenizer.END_ID:
            break

    return tokenizer.decode(jnp.array(toks))
