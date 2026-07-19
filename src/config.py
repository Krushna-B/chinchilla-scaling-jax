import jax.numpy as jnp

# Model Parameters
MODEL_PARAMS = {
    "vocab_size": 14,
    "batch sizes": 64,
    "seq_len": 13,
    "layers": 12,
    "d_model": 512,
    "query heads": 8,
    "MLP dim": 512 * 4,
    "hidden dim": 512 // 8,
    "KV Heads": 4,
    "dtype": jnp.float32,
    "dropout": 0.0,
    "norm_type": "rmsnorm",
    "activation": "gelu",
}
TRAINING_PARAMS = {
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "num_steps": 600,
    "batch_size": 128,
    "log_every": 50,
    "seed": 1337,
    "grad_clip": 1.0,
}

DATA_PARAMS = {
    "min_digits": 1,
    "max_digits": 3,
    "tokens": 1e6,
    "train_size": 980_000,
    "val_size": 10_000,
    "test_size": 10_000,
    "dtype": jnp.int32,
}
