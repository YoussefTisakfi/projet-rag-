"""Transformer décodeur (type GPT) écrit de zéro, et tokenizer BPE appris sur nos données."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<q>", "<a>", "<eos>"]
KV = tuple[torch.Tensor, torch.Tensor]  # clés et valeurs d'une couche d'attention
PAD, Q, A, EOS = range(4)


def train_tokenizer(texts: list[str], vocab_size: int = 2000) -> Tokenizer:
    """BPE au niveau des octets, appris uniquement sur la FAQ (gère accents, darija et emojis)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


@dataclass
class HollerConfig:
    vocab_size: int = 2000
    context: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: HollerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cache: KV | None = None) -> tuple[torch.Tensor, KV]:
        """`cache` = clés/valeurs des positions déjà traitées (génération) : seul le nouveau token est calculé."""
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=2)
        q, k, v = (z.view(b, t, self.n_heads, c // self.n_heads).transpose(1, 2) for z in (q, k, v))
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        # Avec un cache et un seul nouveau token, il voit tout le passé : pas de masque nécessaire.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None and t > 1,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, c)), (k, v)


class Block(nn.Module):
    def __init__(self, cfg: HollerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(),
                                 nn.Linear(4 * cfg.d_model, cfg.d_model), nn.Dropout(cfg.dropout))

    def forward(self, x: torch.Tensor, cache: KV | None = None) -> tuple[torch.Tensor, KV]:
        a, new_cache = self.attn(self.ln1(x), cache)
        x = x + a
        return x + self.mlp(self.ln2(x)), new_cache


class HollerGPT(nn.Module):
    def __init__(self, cfg: HollerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # poids partagés entrée / sortie
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits, _ = self._run(idx)
        loss = None
        if targets is not None:  # -100 = position ignorée (question, remplissage)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    def _run(self, idx: torch.Tensor, caches: list[KV] | None = None, start: int = 0) -> tuple[torch.Tensor, list[KV]]:
        t = idx.size(1)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(start, start + t, device=idx.device)))
        new_caches = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, caches[i] if caches is not None else None)
            new_caches.append(kv)
        return self.head(self.ln_f(x)), new_caches

    @torch.no_grad()
    def generate(self, prompt: list[int], max_new_tokens: int = 200) -> tuple[list[int], float]:
        """Décodage glouton ; renvoie les tokens produits et la probabilité moyenne (confiance)."""
        self.eval()
        ids = list(prompt)
        out: list[int] = []
        probs: list[float] = []
        max_new_tokens = min(max_new_tokens, self.cfg.context - len(ids))
        logits, caches = self._run(torch.tensor([ids]))  # le prompt en une passe
        for _ in range(max_new_tokens):
            p = torch.softmax(logits[0, -1], dim=-1)
            nxt = int(torch.argmax(p))
            probs.append(float(p[nxt]))
            if nxt == EOS:
                break
            ids.append(nxt)
            out.append(nxt)
            if len(ids) >= self.cfg.context:
                break
            logits, caches = self._run(torch.tensor([[nxt]]), caches, start=len(ids) - 1)  # un seul token
        return out, (sum(probs) / len(probs)) if probs else 0.0
