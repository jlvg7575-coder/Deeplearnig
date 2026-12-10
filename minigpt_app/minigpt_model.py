"""MiniGPT (caracteres como tokens): modelo, carregamento e geração.
Mesma arquitetura do treino (minigpt.py): embeddings de token e posição,
L blocos (LayerNorm + atenção causal multi-cabeça + FFN com GELU), LayerNorm final e camada linear."""
import json
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

BASE = Path(__file__).parent
D, T, H = 32, 64, 4


class Head(nn.Module):
    def __init__(s, d, hd, T):
        super().__init__()
        s.key = nn.Linear(d, hd, bias=False); s.query = nn.Linear(d, hd, bias=False)
        s.value = nn.Linear(d, hd, bias=False)
        s.register_buffer("mask", torch.tril(torch.ones(T, T))); s.head_dim = hd

    def forward(s, x, return_all=False):
        Q, K, Vv = s.query(x), s.key(x), s.value(x)
        sc = (Q @ K.transpose(-2, -1)) / (s.head_dim ** 0.5)
        Tc = x.size(1)
        sc = sc.masked_fill(s.mask[:Tc, :Tc] == 0, float("-inf"))
        A = F.softmax(sc, dim=-1)
        out = A @ Vv
        return (out, A) if return_all else out


class MHA(nn.Module):
    def __init__(s, d, h, T):
        super().__init__()
        s.heads = nn.ModuleList([Head(d, d // h, T) for _ in range(h)])
        s.projection = nn.Linear(d, d)

    def forward(s, x):
        return s.projection(torch.cat([hd(x) for hd in s.heads], dim=-1))


class FFN(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):
        return s.net(x)


class Block(nn.Module):
    def __init__(s, d, h, T):
        super().__init__()
        s.ln1 = nn.LayerNorm(d); s.attention = MHA(d, h, T)
        s.ln2 = nn.LayerNorm(d); s.ffn = FFN(d)

    def forward(s, x):
        x = x + s.attention(s.ln1(x))
        return x + s.ffn(s.ln2(x))


class MiniGPT(nn.Module):
    def __init__(s, V, d, T, L, h):
        super().__init__()
        s.T = T
        s.token_embedding = nn.Embedding(V, d); s.position_embedding = nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h, T) for _ in range(L)])
        s.ln_final = nn.LayerNorm(d); s.lm_head = nn.Linear(d, V)

    def forward(s, idx):
        Tc = idx.shape[1]
        x = s.token_embedding(idx) + s.position_embedding(torch.arange(Tc, device=idx.device))
        for b in s.blocks:
            x = b(x)
        return s.lm_head(s.ln_final(x))


class Tokenizer:
    """Vocabulário = caracteres distintos do corpus, em ordem (stoi / itos)."""
    def __init__(s, text):
        s.chars = sorted(set(text)); s.stoi = {c: i for i, c in enumerate(s.chars)}
        s.itos = {i: c for c, i in s.stoi.items()}

    @property
    def V(s): return len(s.chars)
    def known(s, text): return all(c in s.stoi for c in text)
    def unknown(s, text): return sorted({c for c in text if c not in s.stoi})
    def encode(s, text): return [s.stoi[c] for c in text]
    def decode(s, ids): return "".join(s.itos[i] for i in ids)


def load_tokenizer():
    return Tokenizer((BASE / "corpus.txt").read_text(encoding="utf-8"))


def load_model(L, tok):
    m = MiniGPT(tok.V, D, T, L, H)
    m.load_state_dict(torch.load(BASE / "models" / f"model_L{L}.pt", map_location="cpu"))
    return m.eval()


def load_log(L):
    return json.loads((BASE / "models" / f"log_L{L}.json").read_text(encoding="utf-8"))


@torch.no_grad()
def next_char_probs(model, tok, prompt, k=8):
    ids = torch.tensor([tok.encode(prompt)[-model.T:]])
    p = F.softmax(model(ids)[0, -1], -1)
    v, i = torch.topk(p, min(k, tok.V))
    return [(tok.itos[j.item()], x.item()) for x, j in zip(v, i)]


@torch.no_grad()
def generate(model, tok, prompt, n_new=200, temperature=1.0, top_k=0, seed=None):
    """Gera n_new caracteres. temperature<=0 vira escolha gulosa (argmax)."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    idx = torch.tensor([tok.encode(prompt)])
    for _ in range(n_new):
        lg = model(idx[:, -model.T:])[0, -1]
        if temperature <= 0:
            nxt = lg.argmax().view(1)
        else:
            lg = lg / temperature
            if top_k and top_k < lg.numel():
                kth = torch.topk(lg, top_k).values[-1]
                lg = lg.masked_fill(lg < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=g)
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return tok.decode(idx[0].tolist())


@torch.no_grad()
def attention_maps(model, tok, text):
    """Pesos de atenção por bloco e cabeça: lista [bloco][cabeça] de matrizes (t x t)."""
    ids = torch.tensor([tok.encode(text)[-model.T:]])
    x = model.token_embedding(ids) + model.position_embedding(torch.arange(ids.shape[1]))
    maps = []
    for b in model.blocks:
        h = b.ln1(x)
        per_head, outs = [], []
        for hd in b.attention.heads:
            o, A = hd(h, return_all=True)
            per_head.append(A[0].numpy()); outs.append(o)
        maps.append(per_head)
        x = x + b.attention.projection(torch.cat(outs, dim=-1))
        x = x + b.ffn(b.ln2(x))
    return maps
