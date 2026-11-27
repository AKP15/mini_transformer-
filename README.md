# Mini Transformer

A small GPT-style language model written from scratch in PyTorch. It trains on the Tiny Shakespeare dataset at character level and generates Shakespeare-like text.

The goal of this project is learning: every part of a Transformer (embeddings, causal self-attention, multi-head attention, feed-forward network, residual connections, layer normalization) is written out in a single readable file.

## Features

- Character-level tokenizer (`stoi` / `itos`)
- Token embedding and learned positional embedding
- Multi-head causal self-attention with a lower-triangular mask
- Pre-LayerNorm Transformer blocks with residual connections
- Training loop with AdamW and periodic train/validation loss evaluation
- Text generation with temperature sampling
- Full checkpoint saving (weights, optimizer state, vocabulary, config)

## Requirements

- Python 3.8+
- PyTorch

```bash
pip install torch
```

An internet connection is needed on the first run to download the dataset.

## Usage

```bash
python minit.py
```

The script will:

1. Download `input.txt` (Tiny Shakespeare)
2. Build the vocabulary and encode the text
3. Train the model for `max_iters` steps
4. Generate 300 characters starting from the prompt `"ROMEO"`
5. Save the checkpoint to `mini_transformer.pth`

It also runs in Google Colab, where the checkpoint is downloaded automatically at the end.

## Configuration

All settings are at the top of `minit.py`.

| Name | Default | Meaning |
|---|---|---|
| `device` | `'cpu'` | Use `'cuda'` for GPU |
| `batch_size` | 4 | Number of sequences per training step (B) |
| `block_size` | 128 | Characters per sequence, also the context length (T) |
| `embedding_dim` | 128 | Vector size per character (C) |
| `num_heads` | 4 | Attention heads (`embedding_dim` must be divisible by this) |
| `num_layers` | 2 | Number of Transformer blocks |
| `learning_rate` | 0.001 | AdamW learning rate |
| `max_iters` | 600 | Training steps |
| `eval_interval` | 100 | Evaluate every N steps |
| `eval_iters` | 10 | Batches averaged per evaluation |

## Architecture

```
Token IDs                      (B, T)
  -> token embedding           (B, T, C)
  -> + positional embedding    (B, T, C)
  -> Transformer block x N     (B, T, C)
       x = x + attention(ln1(x))
       x = x + feed_forward(ln2(x))
  -> final LayerNorm           (B, T, C)
  -> lm_head (Linear C -> V)   (B, T, V)
Logits
```

With the default config: B = 4, T = 128, C = 128, and V = 65 (vocabulary size of Tiny Shakespeare).

The model has about 430 thousand trainable parameters.

## Project structure

| Section | Description |
|---|---|
| 1-2 | Imports and configuration |
| 3-5 | Dataset loading, tokenizer, train/validation split |
| 6 | `get_batch()` creates input `x` and target `y` (shifted by one character) |
| 7 | `MultiHeadAttention` |
| 8 | `TransformerBlock` |
| 9 | `MiniTransformer` |
| 10-11 | Model initialization, loss function, optimizer |
| 12 | `estimate_loss()` |
| 13 | Training loop |
| 14-15 | `generate()` and sample output |
| 16-17 | Checkpoint saving and download |

## Training loop

Each step does the following:

1. Sample a random batch (`get_batch`)
2. Forward pass to get logits `(B, T, V)`
3. Cross-entropy loss between logits and targets
4. `zero_grad()`, `backward()`, `step()`

At step 0 the loss should be close to `ln(65)`, about 4.17.

## Loading a saved checkpoint

```python
import torch

ckpt = torch.load('mini_transformer.pth')

model = MiniTransformer(
    ckpt['vocab_size'],
    ckpt['embedding_dim'],
    ckpt['num_heads'],
    ckpt['context_length'],
    ckpt['num_layers'],
)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
```

`stoi` and `itos` are stored in the checkpoint so text can be encoded and decoded again.

## Notes

- The default setup (600 steps, batch size 4) is a quick demo. The generated text will look like Shakespeare but will contain many non-words.
- Prompts may only contain characters that appear in the dataset, otherwise `encode` raises a `KeyError`.
- There is no dropout in this model.

## Ideas for improvement

- Increase `max_iters` and `batch_size`, and train on a GPU
- Add dropout and gradient clipping
- Use GELU instead of ReLU
- Add a learning rate schedule
- Replace the character tokenizer with BPE
- Scale up `embedding_dim`, `num_heads` and `num_layers`

## Dataset

Tiny Shakespeare, from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) repository.
