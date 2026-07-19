from flax import nnx
import jax.numpy as jnp

from src.config import MODEL_PARAMS


def make_causal_mask(batch_size, seq_len):
    mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
    mask = mask[None, None, :, :]
    mask = jnp.broadcast_to(mask, (batch_size, 1, seq_len, seq_len))
    return mask


# Transformer Architecture using Grouped Attention and RoPE using Flax (Dense Model)
class DenseModel(nnx.Module):
    def __init__(self, config, rngs: nnx.Rngs) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config["d_model"])
        self.vocab_size = int(config["vocab_size"])
        self.embedding_layer = nnx.Embed(
            self.vocab_size, self.d_model, rngs=rngs
        )  # Embedding Matrix W_e
        self.transformer_layers = nnx.List(
            [
                self.TransformerBlock(config=config, rngs=rngs)
                for _ in range(config["layers"])
            ]
        )
        self.final_rmsnorm = nnx.RMSNorm(num_features=self.d_model, rngs=rngs)
        self.lm_head = nnx.Linear(
            in_features=self.d_model,
            out_features=self.vocab_size,
            param_dtype=config["dtype"],
            rngs=rngs,
        )

    def __call__(self, tokens, deterministic=True, rngs=None):
        x = self.embedding_layer(tokens)
        for transformer_layer in self.transformer_layers:
            x = transformer_layer(x, deterministic=deterministic, rngs=rngs)
        x = self.final_rmsnorm(x)
        logits = self.lm_head(x)
        return logits

    def print_params(self):
        dummy_tokens = jnp.ones(
            (1, MODEL_PARAMS["seq_len"]),
            dtype=jnp.int32,
        )

        print(nnx.tabulate(self, dummy_tokens))

    class TransformerBlock(nnx.Module):
        def __init__(self, config, rngs: nnx.Rngs):
            super().__init__()
            self.config = config
            self.rmsnorm1 = nnx.RMSNorm(num_features=config["d_model"], rngs=rngs)
            self.attention_layer = nnx.MultiHeadAttention(
                num_heads=config["query_heads"],
                qkv_features=config["d_model"],
                num_kv_heads=config["kv_heads"],
                in_features=config["d_model"],
                param_dtype=config["dtype"],
                dropout_rate=config["dropout"],
                attention_fn=self._attention_with_RoPE,
                rngs=rngs,
                decode=False,
            )  # Grouped Attention Layer
            self.rmsnorm2 = nnx.RMSNorm(num_features=config["d_model"], rngs=rngs)
            self.mlp_layer = nnx.Sequential(
                nnx.Linear(
                    in_features=config["d_model"],
                    out_features=config["mlp_dim"],
                    param_dtype=config["dtype"],
                    rngs=rngs,
                ),  # W_up Layer
                nnx.gelu,
                nnx.Linear(
                    in_features=config["mlp_dim"],
                    out_features=config["d_model"],
                    param_dtype=config["dtype"],
                    rngs=rngs,
                ),  # _Wdown Layer
            )

        def __call__(self, x, deterministic=True, rngs=None):
            attn_i = self.rmsnorm1(x)  # (B,T,d)
            batch_size, seq_len, _ = attn_i.shape
            causal_mask = make_causal_mask(batch_size, seq_len)
            attn_o = self.attention_layer(
                attn_i,
                deterministic=deterministic,  # for tabulate / eval
                decode=False,
                mask=causal_mask,
                rngs=rngs,
            )  # (B,T,d)
            x = x + attn_o  # (B,T,d)
            mlp_i = self.rmsnorm2(x)  # (B,T,d)
            mlp_o = self.mlp_layer(mlp_i)  # (B,T,d)
            x = x + mlp_o  # (B,T,d)
            return x  # (B,T,d)

        def _attention_with_RoPE(self, query, key, value, **kwargs):
            query = self._apply_RoPE(query)
            key = self._apply_RoPE(key)
            return nnx.dot_product_attention(query, key, value, **kwargs)

        def _apply_RoPE(self, x, base=10000.0):
            _, seq_len, num_heads, d = x.shape  # (B,T,N,d)
            if d % 2 != 0:
                raise ValueError("RoPE requires head_dim to be even")

            positions = jnp.arange(seq_len)  # (T,)
            dim_idx = jnp.arange(0, d, 2)  # (D/2,)

            frequency_vec = 1 / (base ** (dim_idx / d))
            angles = positions[:, None] * frequency_vec[None, :]  # (T, D/2)

            cos = jnp.cos(angles)[None, :, None, :]  # (1,T,1,D/2)
            sin = jnp.sin(angles)[None, :, None, :]  # (1,T,1,D/2)

            x_even = x[..., 0::2]
            x_odd = x[..., 1::2]

            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos

            out = jnp.stack([out_even, out_odd], axis=-1)
            return out.reshape(x.shape)
