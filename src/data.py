import jax
import jax.numpy as jnp
import numpy as np

from src.config import MODEL_PARAMS, DATA_PARAMS


## First Build Tokenizer to accept digits (0,1...9, +, = <space>,"
class Tokenizer:
    def __init__(self) -> None:
        self.stoi = {
            "0": 0,
            "1": 1,
            "2": 2,
            "3": 3,
            "4": 4,
            "5": 5,
            "6": 6,
            "7": 7,
            "8": 8,
            "9": 9,
            "+": 10,
            " ": 11,
            "=": 12,
            "<end>": 13,
        }
        self.itos = {
            0: "0",
            1: "1",
            2: "2",
            3: "3",
            4: "4",
            5: "5",
            6: "6",
            7: "7",
            8: "8",
            9: "9",
            10: "+",
            11: " ",
            12: "=",
            13: "<end>",
        }
        self.PAD_ID = self.stoi[" "]
        self.END_ID = self.stoi["<end>"]

    # Enocder
    def encode(self, s: str) -> jnp.array:
        output = [self.stoi[c] for c in s]
        return jnp.array(output, dtype=jnp.int32)

    # Decoder
    def decode(self, x) -> str:
        if hasattr(x, "tolist"):
            x = x.tolist()

        output = [self.itos[int(c)] for c in x]
        return "".join(output)


### Creating Addition Dataset
class AdditionDataset:
    def __init__(self, max_num, seed=1337) -> None:
        self.max_num = max_num
        self.seed = seed
        self.dtype = DATA_PARAMS["dtype"]
        self.tokenizer = Tokenizer()
        self.seq_len = MODEL_PARAMS["seq_len"]
        self.max_len = self.seq_len + 1

        self.num_examples = max_num * max_num

        xs = np.full(
            (self.num_examples, self.seq_len),
            self.tokenizer.PAD_ID,
            dtype=np.int32,
        )

        ys = np.full(
            (self.num_examples, self.seq_len),
            self.tokenizer.PAD_ID,
            dtype=np.int32,
        )

        masks = np.zeros(
            (self.num_examples, self.seq_len),
            dtype=np.float32,
        )

        i = 0
        for a in range(max_num):
            for b in range(max_num):
                x, y, m_start, m_end = self._make_example(a, b)

                xs[i, : len(x)] = x  # rest is already 0 = PAD if PAD_ID is 0
                ys[i, : len(y)] = y
                masks[i, m_start:m_end] = 1.0
                i += 1
                if i % 1000 == 0:
                    print(f"Made {i:,} examples so far")

        self.xs = jnp.asarray(xs, dtype=jnp.int32)
        self.ys = jnp.asarray(ys, dtype=jnp.int32)
        self.masks = jnp.asarray(masks, dtype=jnp.float32)

        self.total_tokens = self.xs.shape[0] * self.xs.shape[1]
        self.total_loss_tokens = int(self.masks.sum())

        self.key = jax.random.PRNGKey(seed)

        self.indices = jnp.arange(self.num_examples)
        self.position = 0

        self._shuffle()

    def next_batch(self, batch_size):
        if self.position + batch_size > self.num_examples:
            self._shuffle()

        batch_indices = self.indices[self.position : self.position + batch_size]
        self.position += batch_size

        return {
            "x": self.xs[batch_indices],
            "y": self.ys[batch_indices],
            "mask": self.masks[batch_indices],
        }

    def stats(self):
        return {
            "num_examples": self.num_examples,
            "seq_len": self.seq_len,
            "max_len": self.max_len,
            "total_tokens": self.total_tokens,
            "total_loss_tokens": self.total_loss_tokens,
        }

    def __len__(self):
        return self.num_examples

    def __getitem__(self, idx):
        return self.xs[idx], self.ys[idx], self.masks[idx]

    def _shuffle(self):
        self.key, subkey = jax.random.split(self.key)
        self.indices = jax.random.permutation(subkey, self.indices)
        self.position = 0

    def _make_example(self, a, b):
        prompt = f"{a}+{b}="
        answer = str(a + b)

        prompt_toks = self.tokenizer.encode(prompt).tolist()
        answer_toks = self.tokenizer.encode(answer).tolist()
        answer_toks.append(self.tokenizer.END_ID)

        all_toks = prompt_toks + answer_toks

        x = all_toks[:-1]
        y = all_toks[1:]

        start = len(prompt_toks) - 1
        end = len(prompt_toks) + len(answer_toks) - 1
        return x, y, start, end

    def save(self, path):
        np.savez_compressed(
            path,
            xs=np.asarray(self.xs),
            ys=np.asarray(self.ys),
            masks=np.asarray(self.masks),
            max_num=self.max_num,
            seq_len=self.seq_len,
            max_len=self.max_len,
            num_examples=self.num_examples,
            total_tokens=self.total_tokens,
            total_loss_tokens=self.total_loss_tokens,
            seed=self.seed,
        )

    @classmethod
    def load(cls, path, seed=1337):
        obj = cls.__new__(cls)

        saved = np.load(path)

        obj.max_num = int(saved["max_num"])
        obj.seed = seed
        obj.dtype = DATA_PARAMS["dtype"]
        obj.tokenizer = Tokenizer()
        obj.seq_len = int(saved["seq_len"])
        obj.max_len = int(saved["max_len"])
        obj.num_examples = int(saved["num_examples"])

        obj.xs = jnp.asarray(saved["xs"], dtype=jnp.int32)
        obj.ys = jnp.asarray(saved["ys"], dtype=jnp.int32)
        obj.masks = jnp.asarray(saved["masks"], dtype=jnp.float32)

        obj.total_tokens = int(saved["total_tokens"])
        obj.total_loss_tokens = int(saved["total_loss_tokens"])

        obj.key = jax.random.PRNGKey(seed)
        obj.indices = jnp.arange(obj.num_examples)
        obj.position = 0
        obj._shuffle()

        return obj


# Character-level text tokenzizer
class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s):
        return np.array([self.stoi[c] for c in s], dtype=np.int32)

    def decode(self, x):
        if hasattr(x, "tolist"):
            x = x.tolist()
        return "".join(self.itos[int(c)] for c in x)


# Character-level text dataset
class TextDataset:
    """Char-level LM dataset over a plain-text corpus.
    Represents the D in the Chincillia laws results, # of trainign tokens
    """

    def __init__(self, path, seq_len=256, seed=1337, max_chars=None, val_frac=0.005):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read(int(max_chars) if max_chars else -1)

        self.seq_len = seq_len
        self.seed = seed
        self.tokenizer = CharTokenizer(text)
        self.vocab_size = self.tokenizer.vocab_size

        ids = self.tokenizer.encode(text)
        n_val = max(int(len(ids) * val_frac), 10 * (seq_len + 1))
        self.train_ids = ids[:-n_val]
        self.val_ids = ids[-n_val:]

        self.total_tokens = int(len(self.train_ids))
        self.total_loss_tokens = self.total_tokens

        self.rng = np.random.default_rng(seed)

    def _sample(self, batch_size, ids, rng):
        starts = rng.integers(0, len(ids) - self.seq_len - 1, size=batch_size)
        window = np.stack([ids[s : s + self.seq_len + 1] for s in starts])
        return {
            "x": jnp.asarray(window[:, :-1], dtype=jnp.int32),
            "y": jnp.asarray(window[:, 1:], dtype=jnp.int32),
            "mask": jnp.ones((batch_size, self.seq_len), dtype=jnp.float32),
        }

    def next_batch(self, batch_size):
        return self._sample(batch_size, self.train_ids, self.rng)

    def val_batch(self, batch_size, seed=0):
        rng = np.random.default_rng(self.seed + 1_000_003 + seed)
        return self._sample(batch_size, self.val_ids, rng)

    def stats(self):
        return {
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "train_tokens": int(len(self.train_ids)),
            "val_tokens": int(len(self.val_ids)),
            "total_tokens": self.total_tokens,
            "total_loss_tokens": self.total_loss_tokens,
        }
