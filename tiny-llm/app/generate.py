import torch
import torch.nn as nn
import torch.nn.functional as F
import requests

device = "cuda" if torch.cuda.is_available() else "cpu"

# ========================
# 1. Load Dataset (for vocab only)
# ========================

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = requests.get(url).text

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return "".join([itos[i] for i in l])

block_size = 128


# ========================
# 2. TinyGPT Model (same as training)
# ========================

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        d_model = 128
        n_heads = 4
        n_layers = 4

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            activation="gelu",
            batch_first=True,
        )

        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=device)

        x = self.token_embedding(x) + self.position_embedding(pos)
        x = self.blocks(x)
        x = self.ln(x)
        logits = self.fc(x)

        return logits


# ========================
# 3. Load Trained Weights
# ========================

model = TinyGPT().to(device)
model.load_state_dict(torch.load("tinygpt.pth", map_location=device))
model.eval()


# ========================
# 4. Text Generation
# ========================

def generate(start, max_new_tokens=200, temperature=1.0):
    idx = torch.tensor([encode(start)], dtype=torch.long).to(device)

    for _ in range(max_new_tokens):

        # 🔥 keep only last block_size tokens
        idx_cond = idx[:, -block_size:]

        logits = model(idx_cond)
        logits = logits[:, -1, :]
        probs = F.softmax(logits / temperature, dim=-1)

        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)

    return decode(idx[0].tolist())


# ========================
# 5. Interactive Loop
# ========================

print("TinyGPT loaded. Type your prompt.")
print("Type 'exit' to quit.\n")

while True:
    prompt = input(">> ")

    if prompt.lower() == "exit":
        break

    output = generate(prompt, max_new_tokens=200, temperature=0.9)
    print("\n" + output + "\n")