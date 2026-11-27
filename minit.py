# 1. IMPORT LIBRARIES

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import urllib.request


# 2. CONFIGURATION

device = 'cpu'

batch_size = 4
block_size = 128

embedding_dim = 128
num_heads = 4
num_layers = 2

learning_rate = 0.001
max_iters = 600

eval_iters = 10
eval_interval = 100

print("Device:", device)
print("PyTorch Version:", torch.__version__)


# 3. DATASET LOADING

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

file_path = "input.txt"

urllib.request.urlretrieve(url, file_path)

with open(file_path, 'r', encoding='utf-8') as f:
    text = f.read()

print("Dataset Loaded!")
print("Total Characters:", len(text))


# 4. TOKENIZER

chars = sorted(list(set(text)))

vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(text):
    return torch.tensor(
        [stoi[ch] for ch in text],
        dtype=torch.long
    )


def decode(ids):
    return ''.join(
        [itos[i] for i in ids.tolist()]
    )


data = encode(text)

print("Vocabulary Size:", vocab_size)


# 5. TRAIN / VALIDATION SPLIT

split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print("Train Characters:", len(train_data))
print("Validation Characters:", len(val_data))


# 6. BATCH GENERATION

def get_batch(split):

    if split == 'train':
        source = train_data
    else:
        source = val_data

    ix = torch.randint(
        len(source) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(device), y.to(device)


# 7. MULTI-HEAD CAUSAL SELF-ATTENTION

class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.proj = nn.Linear(embedding_dim, embedding_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x):

        B, T, C = x.shape

        Q = self.query(x).view(
            B, T, self.num_heads, self.head_size
        ).transpose(1, 2)

        K = self.key(x).view(
            B, T, self.num_heads, self.head_size
        ).transpose(1, 2)

        V = self.value(x).view(
            B, T, self.num_heads, self.head_size
        ).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_size)

        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float('-inf')
        )

        weights = torch.softmax(scores, dim=-1)

        output = weights @ V

        output = output.transpose(1, 2).contiguous().view(B, T, C)

        output = self.proj(output)

        return output


# 8. TRANSFORMER BLOCK

class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, context_length):

        super().__init__()

        self.ln1 = nn.LayerNorm(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            context_length
        )

        self.ln2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x


# 9. COMPLETE MINI TRANSFORMER

class MiniTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        context_length,
        num_layers
    ):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embedding_dim,
                num_heads,
                context_length
            )
            for _ in range(num_layers)
        ])

        self.final_ln = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, idx):

        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        positions = torch.arange(T, device=idx.device)

        pos_emb = self.position_embedding(positions)

        x = token_emb + pos_emb

        x = self.blocks(x)

        x = self.final_ln(x)

        logits = self.lm_head(x)

        return logits


# 10. MODEL INITIALIZATION

model = MiniTransformer(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=block_size,
    num_layers=num_layers
).to(device)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Model Initialized!")
print("Trainable Parameters:", total_params)


# 11. LOSS FUNCTION AND OPTIMIZER

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# 12. EVALUATION FUNCTION

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ['train', 'val']:

        losses = []

        for _ in range(eval_iters):

            xb, yb = get_batch(split)

            logits = model(xb)

            B, T, C = logits.shape

            loss = loss_fn(
                logits.view(B * T, C),
                yb.view(B * T)
            )

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# 13. TRAINING LOOP

print("\nTraining Started!")

model.train()

for step in range(max_iters):

    xb, yb = get_batch('train')

    logits = model(xb)

    B, T, C = logits.shape

    loss = loss_fn(
        logits.view(B * T, C),
        yb.view(B * T)
    )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if step % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train Loss = {losses['train']:.4f}, "
            f"Val Loss = {losses['val']:.4f}"
        )

print("Training Completed!")


# 14. TEXT GENERATION

@torch.no_grad()
def generate(idx, max_new_tokens, temperature=1.0):

    model.eval()

    for _ in range(max_new_tokens):

        idx_cond = idx[:, -block_size:]

        logits = model(idx_cond)

        logits = logits[:, -1, :]

        logits = logits / temperature

        probs = torch.softmax(logits, dim=-1)

        idx_next = torch.multinomial(
            probs,
            num_samples=1
        )

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


# 15. GENERATE SAMPLE TEXT

prompt = "ROMEO"

context = encode(prompt).unsqueeze(0).to(device)

generated_ids = generate(
    context,
    max_new_tokens=300,
    temperature=1.0
)

generated_text = decode(
    generated_ids[0].cpu()
)

print("\nGenerated Text:")
print(generated_text)


# 16. SAVE COMPLETE MODEL CHECKPOINT

checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),

    'stoi': stoi,
    'itos': itos,

    'vocab_size': vocab_size,
    'embedding_dim': embedding_dim,
    'num_heads': num_heads,
    'context_length': block_size,
    'num_layers': num_layers
}

torch.save(
    checkpoint,
    'mini_transformer.pth'
)

print("\nModel Saved Successfully!")


# 17. DOWNLOAD MODEL

try:

    from google.colab import files

    files.download('mini_transformer.pth')

    print("Model Download Started!")

except ImportError:

    print("Not running in Google Colab.")
    print("Model is saved as mini_transformer.pth")


# PROJECT COMPLETED

