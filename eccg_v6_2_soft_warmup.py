# -*- coding: utf-8 -*-
"""
ECCG v6.2 (Soft Warmup): SciBERT + BiGRU + TransformerDecoder + ECCG
(Label-aware Evidence Modulation, Stability Regularization, Threshold Search, and Hierarchy Constraints)
"""

import ast
import datetime
import glob
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer


# =====================================================
# Logging
# =====================================================
LOG_DIR = Path("./logs/eccg_v6_2_soft_warmup_seed2028")
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / f"eccg_v6_2_soft_warmup_seed2028_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


class Logger:
    def __init__(self, f):
        self.terminal = sys.stdout
        self.log = open(f, "a", buffering=1, encoding="utf-8")

    def write(self, m):
        self.terminal.write(m)
        self.log.write(m)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


sys.stdout = sys.stderr = Logger(LOG_FILE)
print(f"[LOGGER] -> {LOG_FILE}")


# =====================================================
# Config
# =====================================================
@dataclass
class Cfg:
    # ---------------- Data ----------------
    csv: str = "./data/openalex_l1_l2_dataset_40000.csv"
    title_col: str = "title"
    abstract_col: str = "abstract"
    l1_col: str = "l1_fields"
    l2_col: str = "l2_subfields"
    id_col: str = "openalex_id"

    # Optional L1 -> L2 hierarchy tree
    use_hier_constraint: bool = False
    l1_l2_tree_json: str = "./data/l1_l2_tree.json"
    hier_use_pred_l1_union: bool = True
    hier_hard_mask: bool = True
    hier_soft_penalty: float = 2.5

    # ---------------- Model (SciBERT) ----------------
    model_local_dir: str = "allenai/scibert_scivocab_uncased"

    # ---------------- Chunking ----------------
    max_len: int = 512
    chunk_len: int = 480
    max_chunks: int = 4

    # ---------------- Training ----------------
    batch: int = 20
    eval_batch: int = 12
    epochs: int = 25

    lr_enc: float = 2e-5
    lr_dec: float = 7e-5
    weight_decay: float = 0.01

    use_amp: bool = True
    grad_clip: float = 1.0

    use_scheduler: bool = True
    warmup_ratio: float = 0.08

    use_early_stop: bool = False
    early_patience: int = 4
    early_metric: str = "L2_micro"  # "L2_micro" or "L2_macro"

    # ---------------- Encoder ----------------
    bigru_hidden: int = 384
    dropout: float = 0.1

    # ---------------- Transformer Decoder ----------------
    attn_heads: int = 8
    num_layers: int = 3

    # ---------------- ECCG ----------------
    use_eccg: bool = True
    eccg_num_clusters: int = 16
    eccg_num_prototypes: int = 64
    eccg_temp: float = 0.2
    eccg_k_proto: int = 4

    # ECCG stability regularization
    eccg_use_balance_loss: bool = True
    eccg_balance_weight: float = 0.08
    eccg_use_proto_ortho: bool = True
    eccg_proto_ortho_weight: float = 0.02
    eccg_use_route_entropy: bool = True
    eccg_route_entropy_weight: float = 0.02

    eccg_node_dropout: float = 0.1

    # ---------------- Evidence Modulation ----------------
    use_evidence_modulation: bool = True
    use_logit_gate_fusion: bool = True

    # ---------------- Loss ----------------
    use_asl: bool = False
    asl_gamma_pos: float = 0.0
    asl_gamma_neg: float = 2.0
    asl_clip: float = 0.05

    # ---------------- Threshold Search ----------------
    use_threshold_search: bool = True
    thr_mode: str = "global"  # "global" or "per_label"
    thr_grid: Tuple[float, float, float] = (0.05, 0.85, 0.05)
    thr_opt_metric: str = "micro"  # "micro" or "macro"

    # ---------------- Reproducibility ----------------
    seed: int = 2028
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # ---------------- DataLoader ----------------
    num_workers: int = 0
    pin_memory: bool = True

    # ---------------- Checkpointing ----------------
    save_best: bool = True
    ckpt_dir: str = str(LOG_DIR / "checkpoints")
    ckpt_metric: str = "L2_micro"


CFG = Cfg()


# =====================================================
# Utils
# =====================================================
def set_seed(seed: int = 2028):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cudnn.deterministic = True
    cudnn.benchmark = False


def seed_worker(worker_id: int):
    """Set DataLoader worker seed for reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def safe_list(x):
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    try:
        return ast.literal_eval(x)
    except Exception:
        try:
            return json.loads(x)
        except Exception:
            return []


def split_df(df, cfg):
    ids = df[cfg.id_col].astype(str).unique()
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(ids)
    n = len(ids)
    v = int(n * cfg.val_ratio)
    t = int(n * cfg.test_ratio)
    return (
        df[df[cfg.id_col].isin(ids[v + t:])].reset_index(drop=True),
        df[df[cfg.id_col].isin(ids[:v])].reset_index(drop=True),
        df[df[cfg.id_col].isin(ids[v : v + t])].reset_index(drop=True),
    )


def build_label_map(rows):
    labs = sorted(list({l for row in rows for l in row}))
    mp = {l: i for i, l in enumerate(labs)}
    return mp, labs


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fmt(s: dict) -> str:
    out = [
        f"micro_f1={s.get('micro_f1', 0):.4f}",
        f"macro_f1={s.get('macro_f1', 0):.4f}",
    ]
    if "micro_p" in s:
        out.append(f"micro_p={s['micro_p']:.4f}")
    if "micro_r" in s:
        out.append(f"micro_r={s['micro_r']:.4f}")
    if "macro_p" in s:
        out.append(f"macro_p={s['macro_p']:.4f}")
    if "macro_r" in s:
        out.append(f"macro_r={s['macro_r']:.4f}")
    return " ".join(out)


# =====================================================
# Hierarchy Constraint (L1 -> L2)
# =====================================================
def load_l1_l2_tree(tree_path: str) -> Optional[dict]:
    try:
        if not os.path.exists(tree_path):
            print(f"[HIER] json not found: {tree_path} (skip)")
            return None
        with open(tree_path, "r", encoding="utf-8") as f:
            tree = json.load(f)
        print(f"[HIER] loaded tree: {tree_path}")
        return tree
    except Exception as e:
        print(f"[HIER] failed to load tree: {e}")
        return None


def build_l1_to_l2_allowed_mask(tree: dict, l1_list: List[str], l2_list: List[str]) -> np.ndarray:
    """
    Build mask of shape (nL1, nL2) where mask[i, j] = 1 indicates L1_i allows L2_j.
    Supports both {"L1": ["L2a", ...]} and nested dict formats.
    """
    nL1, nL2 = len(l1_list), len(l2_list)
    l2_index = {l2: j for j, l2 in enumerate(l2_list)}
    mask = np.zeros((nL1, nL2), dtype=np.float32)

    def extract_l2s(node) -> List[str]:
        if node is None:
            return []
        if isinstance(node, list):
            return [x for x in node if isinstance(x, str)]
        if isinstance(node, dict):
            for key in ["children", "subfields", "l2", "L2", "nodes"]:
                if key in node:
                    return extract_l2s(node[key])
            out = []
            for v in node.values():
                out.extend(extract_l2s(v))
            return out
        if isinstance(node, str):
            return [node]
        return []

    for i, l1 in enumerate(l1_list):
        if l1 not in tree:
            continue
        l2s = extract_l2s(tree[l1])
        for l2 in l2s:
            if l2 in l2_index:
                mask[i, l2_index[l2]] = 1.0

    return mask


def apply_hier_constraint_logits(
    logits_l2: torch.Tensor,
    logits_l1: torch.Tensor,
    l1_to_l2_mask: torch.Tensor,
    cfg: Cfg,
) -> torch.Tensor:
    """Constrain L2 logits during inference using the union of predicted L1 labels."""
    if l1_to_l2_mask is None:
        return logits_l2

    with torch.no_grad():
        p1 = torch.sigmoid(logits_l1)
        sel = (p1 >= 0.5).float()  # (B, nL1)

        # Fallback to top-1 L1 if no L1 label exceeds threshold
        none = (sel.sum(dim=1, keepdim=True) == 0).float()
        if none.sum() > 0:
            top1 = torch.zeros_like(sel)
            idx = torch.argmax(p1, dim=1)
            top1[torch.arange(sel.size(0), device=sel.device), idx] = 1.0
            sel = sel * (1.0 - none) + top1 * none

        allowed = torch.matmul(sel, l1_to_l2_mask)  # (B, nL2)
        allowed = (allowed > 0).float()

    if cfg.hier_hard_mask:
        neg_inf = torch.full_like(logits_l2, -1e9)
        return torch.where(allowed > 0, logits_l2, neg_inf)
    else:
        return logits_l2 - (1.0 - allowed) * cfg.hier_soft_penalty


# =====================================================
# Dataset
# =====================================================
class PaperDS(Dataset):
    def __init__(self, df, tok, l1map, l2map, cfg):
        self.df = df
        self.tok = tok
        self.l1map = l1map
        self.l2map = l2map
        self.cfg = cfg

    def __len__(self):
        return len(self.df)

    def encode(self, labels, mp):
        y = np.zeros(len(mp), dtype=np.float32)
        for l in labels:
            if l in mp:
                y[mp[l]] = 1.0
        return torch.tensor(y)

    def chunk(self, text):
        enc = self.tok(text, truncation=False)
        ids = enc["input_ids"]
        out_ids = []
        out_att = []
        step = self.cfg.chunk_len - 2

        i = 0
        while i < len(ids) and len(out_ids) < self.cfg.max_chunks:
            piece = ids[i : i + step]
            piece = [self.tok.cls_token_id] + piece + [self.tok.sep_token_id]
            att = [1] * len(piece)

            pad = self.cfg.max_len - len(piece)
            if pad > 0:
                piece += [self.tok.pad_token_id] * pad
                att += [0] * pad

            out_ids.append(piece)
            out_att.append(att)
            i += step

        while len(out_ids) < self.cfg.max_chunks:
            out_ids.append(
                [self.tok.cls_token_id, self.tok.sep_token_id]
                + [self.tok.pad_token_id] * (self.cfg.max_len - 2)
            )
            out_att.append([1, 1] + [0] * (self.cfg.max_len - 2))

        return torch.tensor(out_ids), torch.tensor(out_att)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        text = (r[self.cfg.title_col] or "") + " " + (r[self.cfg.abstract_col] or "")
        K, A = self.chunk(text)

        L1 = self.encode(safe_list(r[self.cfg.l1_col]), self.l1map)
        L2 = self.encode(safe_list(r[self.cfg.l2_col]), self.l2map)
        return {"ids": K, "att": A, "L1": L1, "L2": L2}


# =====================================================
# Encoder
# =====================================================
class ChunkBERT_BiGRU_Encoder(nn.Module):
    def __init__(self, bert, cfg):
        super().__init__()
        self.bert = bert
        H = bert.config.hidden_size
        self.bigru = nn.GRU(H, cfg.bigru_hidden, batch_first=True, bidirectional=True)
        self.out_dim = cfg.bigru_hidden * 2
        self.cfg = cfg
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, ids, att):
        B, K, L = ids.size()
        chunk_means = []
        all_tokens = []
        all_masks = []

        for k in range(K):
            out = self.bert(
                input_ids=ids[:, k],
                attention_mask=att[:, k],
            ).last_hidden_state  # (B, L, H)
            mask = att[:, k].unsqueeze(-1)  # (B, L, 1)

            mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
            chunk_means.append(mean)

            all_tokens.append(out)
            all_masks.append(att[:, k])

        seq = torch.stack(chunk_means, 1)  # (B, K, H)
        seq, _ = self.bigru(seq)
        seq = self.drop(seq)

        all_tok = torch.cat(all_tokens, 1)  # (B, K*L, H)
        all_mask = torch.cat(all_masks, 1)  # (B, K*L)
        doc_emb = seq.mean(1)  # (B, H)
        return seq, all_tok, all_mask, doc_emb


# =====================================================
# Loss: Asymmetric Loss (Optional)
# =====================================================
class AsymmetricLossOptimized(nn.Module):
    """Asymmetric Loss for multi-label long-tail classification."""

    def __init__(self, gamma_neg=2, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets):
        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        log_pos = torch.log(xs_pos.clamp(min=self.eps))
        log_neg = torch.log(xs_neg.clamp(min=self.eps))

        w_pos = torch.pow(1 - xs_pos, self.gamma_pos)
        w_neg = torch.pow(xs_pos, self.gamma_neg)

        loss = -targets * w_pos * log_pos - (1 - targets) * w_neg * log_neg
        return loss.mean()


# =====================================================
# ECCG v6.2 Module
# =====================================================
class ECCGModule_v6_2(nn.Module):
    """
    ECCG module with stability regularization:
    - balance loss: encourages uniform cluster usage to prevent collapse
    - proto ortho loss: encourages prototype decorrelation
    - route entropy loss: regularizes Top-K routing sharpness
    - node dropout: applies dropout to cluster_nodes and routed_proto
    """

    def __init__(self, hidden_dim, num_clusters, num_prototypes, temp=0.2, k_proto=6, node_dropout=0.1):
        super().__init__()
        self.num_clusters = num_clusters
        self.num_prototypes = num_prototypes
        self.temp = temp
        self.k_proto = k_proto
        self.node_dropout = node_dropout

        self.clusters = nn.Parameter(torch.randn(num_clusters, hidden_dim))
        nn.init.xavier_uniform_(self.clusters)

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))
        nn.init.xavier_uniform_(self.prototypes)

        self.w_raw = nn.Parameter(torch.zeros(2))

        self.Wc = nn.Linear(hidden_dim, hidden_dim)
        self.Wp = nn.Linear(hidden_dim, hidden_dim)

        self.drop = nn.Dropout(node_dropout)

    def forward(self, tokens, mask, doc_emb, label_queries):
        """
        Args:
            tokens:        (B, T, H)
            mask:          (B, T)
            doc_emb:       (B, H)
            label_queries: (L, H)
        Returns:
            label_memory:  (B, L, H)
            reg:           dict of regularization scalar tensors
        """
        B, T, H = tokens.size()
        Kc = self.num_clusters
        P = self.num_prototypes

        reg = {}

        # Step 1: token -> soft cluster
        sim = torch.einsum("bth,kh->btk", tokens, self.clusters) / self.temp  # (B, T, Kc)
        sim = sim.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        alpha = sim.softmax(dim=-1)  # (B, T, Kc)

        weighted = torch.einsum("btk,bth->bkh", alpha, tokens)
        norm = alpha.sum(dim=1).unsqueeze(-1).clamp(min=1e-6)
        cluster_nodes = weighted / norm  # (B, Kc, H)

        # Balance loss: KL(usage || uniform)
        usage = alpha.mean(dim=(0, 1))  # (Kc,)
        uniform = torch.full_like(usage, 1.0 / Kc)
        usage_c = usage.clamp(min=1e-8)
        reg["balance"] = torch.sum(usage_c * torch.log(usage_c / uniform))

        # Step 2: cluster + doc routing to prototypes
        score_c = torch.matmul(cluster_nodes, self.prototypes.T)  # (B, Kc, P)
        score_d = torch.matmul(doc_emb, self.prototypes.T).unsqueeze(1).expand(-1, Kc, -1)  # (B, Kc, P)

        w = torch.softmax(self.w_raw, dim=0)
        score = w[0] * score_c + w[1] * score_d  # (B, Kc, P)

        k = min(self.k_proto, P)
        top_val, top_idx = score.topk(k=k, dim=-1)  # (B, Kc, k)
        route_weight = torch.softmax(top_val / self.temp, dim=-1)  # (B, Kc, k)

        # Negative entropy penalty (closer to 0 means sharper routing)
        reg["route_entropy"] = torch.mean(
            torch.sum(route_weight * torch.log(route_weight.clamp(min=1e-8)), dim=-1)
        )

        proto_topk = self.prototypes[top_idx]  # (B, Kc, k, H)
        routed_proto = (route_weight.unsqueeze(-1) * proto_topk).sum(dim=2)  # (B, Kc, H)

        cluster_nodes = self.drop(cluster_nodes)
        routed_proto = self.drop(routed_proto)

        # Step 3: label-aware memory readout
        C = self.Wc(cluster_nodes)  # (B, Kc, H)
        P_ = self.Wp(routed_proto)  # (B, Kc, H)

        L_Q = label_queries.unsqueeze(0)  # (1, L, H)

        att_c = (torch.einsum("ilh,bkh->blk", L_Q, C) / math.sqrt(H)).softmax(dim=-1)
        C_l = torch.einsum("blk,bkh->blh", att_c, cluster_nodes)  # (B, L, H)

        att_p = (torch.einsum("ilh,bkh->blk", L_Q, P_) / math.sqrt(H)).softmax(dim=-1)
        P_l = torch.einsum("blk,bkh->blh", att_p, routed_proto)  # (B, L, H)

        label_memory = C_l + P_l  # (B, L, H)

        # Prototype orthogonality loss
        proto_n = F.normalize(self.prototypes, dim=-1)
        gram = torch.matmul(proto_n, proto_n.T)  # (P, P)
        I = torch.eye(gram.size(0), device=gram.device)
        reg["proto_ortho"] = torch.mean((gram - I) ** 2)

        return label_memory, reg


# =====================================================
# Fusion & Modulation Modules
# =====================================================
class LabelAwareFusionGate(nn.Module):
    """logits_final[label] = logits_text[label] + sigmoid(gate[label]) * logits_eccg[label]"""

    def __init__(self, num_labels):
        super().__init__()
        self.gate = nn.Parameter(torch.full((num_labels,), -2.0))

    def forward(self, logits_text, logits_eccg):
        g = torch.sigmoid(self.gate).unsqueeze(0)
        return logits_text + g * logits_eccg


class LabelEvidenceModulation(nn.Module):
    """Modulate per-label hidden states: H_text' = H_text + alpha(label) * H_eccg."""

    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, H_text, H_eccg):
        alpha = torch.sigmoid(self.mlp(torch.cat([H_text, H_eccg], dim=-1)))  # (B, L, 1)
        return H_text + alpha * H_eccg


class LabelQueryDecoder(nn.Module):
    """Label-Query Transformer Decoder."""

    def __init__(self, hidden_dim, num_labels, num_layers, num_heads, dropout=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.label_queries = nn.Parameter(torch.randn(num_labels, hidden_dim))
        nn.init.xavier_uniform_(self.label_queries)

        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_labels)

    def forward(self, memory, return_hidden: bool = False):
        B = memory.size(0)
        Q = self.label_queries.unsqueeze(0).expand(B, -1, -1)  # (B, L, H)

        out = self.norm(self.decoder(Q, memory))  # (B, L, H)
        logits = self.fc(out).diagonal(dim1=1, dim2=2)  # (B, L)

        if return_hidden:
            return out, logits
        return logits


class LabelAwareECCGDecoder(nn.Module):
    def __init__(self, hidden_dim, num_labels):
        super().__init__()
        self.num_labels = num_labels
        self.fc = nn.Linear(hidden_dim, num_labels)

    def forward(self, label_memory):
        return self.fc(label_memory).diagonal(dim1=1, dim2=2)  # (B, L)


# =====================================================
# Fused Model v6.2
# =====================================================
class FusedECCGTFDecoder_v6_2(nn.Module):
    def __init__(self, bert, cfg: Cfg, nL1, nL2):
        super().__init__()
        self.cfg = cfg

        self.enc = ChunkBERT_BiGRU_Encoder(bert, cfg)
        H = self.enc.out_dim
        self.hidden_dim = H

        if cfg.use_eccg:
            self.eccg = ECCGModule_v6_2(
                hidden_dim=H,
                num_clusters=cfg.eccg_num_clusters,
                num_prototypes=cfg.eccg_num_prototypes,
                temp=cfg.eccg_temp,
                k_proto=cfg.eccg_k_proto,
                node_dropout=cfg.eccg_node_dropout,
            )

        self.dec_text_L1 = LabelQueryDecoder(H, nL1, cfg.num_layers, cfg.attn_heads, cfg.dropout)
        self.dec_text_L2 = LabelQueryDecoder(H, nL2, cfg.num_layers, cfg.attn_heads, cfg.dropout)

        if cfg.use_eccg:
            self.dec_eccg_L1 = LabelAwareECCGDecoder(H, nL1)
            self.dec_eccg_L2 = LabelAwareECCGDecoder(H, nL2)

        self.fusion_L1 = LabelAwareFusionGate(nL1)
        self.fusion_L2 = LabelAwareFusionGate(nL2)

        if cfg.use_evidence_modulation:
            self.evidence_mod_L1 = LabelEvidenceModulation(H, dropout=cfg.dropout)
            self.evidence_mod_L2 = LabelEvidenceModulation(H, dropout=cfg.dropout)
            self.fc_L1_final = nn.Linear(H, nL1)
            self.fc_L2_final = nn.Linear(H, nL2)

    def forward(self, ids, att, warmup_alpha=1.0):
        seq, all_tok, all_mask, doc_emb = self.enc(ids, att)
        aux = {}

        # Text branch
        if self.cfg.use_evidence_modulation:
            H1_text, logits_L1_text = self.dec_text_L1(seq, return_hidden=True)
            H2_text, logits_L2_text = self.dec_text_L2(seq, return_hidden=True)
        else:
            logits_L1_text = self.dec_text_L1(seq)
            logits_L2_text = self.dec_text_L2(seq)

        aux["logits_L1_text"] = logits_L1_text
        aux["logits_L2_text"] = logits_L2_text

        if not self.cfg.use_eccg:
            return logits_L1_text, logits_L2_text, aux

        # ECCG label memory (L1/L2)
        label_memory_L1, reg1 = self.eccg(
            all_tok, all_mask, doc_emb, self.dec_text_L1.label_queries
        )
        label_memory_L2, reg2 = self.eccg(
            all_tok, all_mask, doc_emb, self.dec_text_L2.label_queries
        )

        # Soft warmup: scale ECCG output and regularization when alpha < 1.0
        if warmup_alpha < 1.0:
            label_memory_L1 = label_memory_L1 * warmup_alpha
            label_memory_L2 = label_memory_L2 * warmup_alpha
            for k in reg1:
                reg1[k] = reg1[k] * warmup_alpha
            for k in reg2:
                reg2[k] = reg2[k] * warmup_alpha

        aux["eccg_reg_L1"] = reg1
        aux["eccg_reg_L2"] = reg2

        logits_L1_eccg = self.dec_eccg_L1(label_memory_L1)
        logits_L2_eccg = self.dec_eccg_L2(label_memory_L2)
        aux["logits_L1_eccg"] = logits_L1_eccg
        aux["logits_L2_eccg"] = logits_L2_eccg

        if self.cfg.use_logit_gate_fusion:
            logits_L1_gate = self.fusion_L1(logits_L1_text, logits_L1_eccg)
            logits_L2_gate = self.fusion_L2(logits_L2_text, logits_L2_eccg)
        else:
            logits_L1_gate = logits_L1_text
            logits_L2_gate = logits_L2_text
        aux["logits_L1_gate"] = logits_L1_gate
        aux["logits_L2_gate"] = logits_L2_gate

        if self.cfg.use_evidence_modulation:
            H1_fused = self.evidence_mod_L1(H1_text, label_memory_L1)
            H2_fused = self.evidence_mod_L2(H2_text, label_memory_L2)

            logits_L1_mod = self.fc_L1_final(H1_fused).diagonal(dim1=1, dim2=2)
            logits_L2_mod = self.fc_L2_final(H2_fused).diagonal(dim1=1, dim2=2)

            aux["logits_L1_mod"] = logits_L1_mod
            aux["logits_L2_mod"] = logits_L2_mod

            logits_L1_final = logits_L1_mod
            logits_L2_final = logits_L2_mod
        else:
            logits_L1_final = logits_L1_gate
            logits_L2_final = logits_L2_gate

        aux["logits_L1_final"] = logits_L1_final
        aux["logits_L2_final"] = logits_L2_final

        return logits_L1_final, logits_L2_final, aux


# =====================================================
# Metrics + Threshold Search
# =====================================================
def eval_scores(y_true, y_prob, thr=0.5):
    yp = (y_prob >= thr).astype(int)
    return {
        "micro_f1": f1_score(y_true, yp, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, yp, average="macro", zero_division=0),
        "micro_p": precision_score(y_true, yp, average="micro", zero_division=0),
        "micro_r": recall_score(y_true, yp, average="micro", zero_division=0),
        "macro_p": precision_score(y_true, yp, average="macro", zero_division=0),
        "macro_r": recall_score(y_true, yp, average="macro", zero_division=0),
    }


def eval_scores_per_label(y_true, y_prob, thr_vec: np.ndarray):
    yp = (y_prob >= thr_vec.reshape(1, -1)).astype(int)
    return {
        "micro_f1": f1_score(y_true, yp, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, yp, average="macro", zero_division=0),
        "micro_p": precision_score(y_true, yp, average="micro", zero_division=0),
        "micro_r": recall_score(y_true, yp, average="micro", zero_division=0),
    }


def search_threshold_global(y_true, y_prob, cfg: Cfg) -> float:
    start, end, step = cfg.thr_grid
    best_thr = 0.5
    best = -1

    grid = np.arange(start, end + 1e-9, step)
    for thr in grid:
        s = eval_scores(y_true, y_prob, thr)
        key = "micro_f1" if cfg.thr_opt_metric == "micro" else "macro_f1"
        if s[key] > best:
            best = s[key]
            best_thr = float(thr)
    return best_thr


def search_threshold_per_label(y_true, y_prob, cfg: Cfg) -> np.ndarray:
    start, end, step = cfg.thr_grid
    grid = np.arange(start, end + 1e-9, step)

    L = y_true.shape[1]
    thr_vec = np.full((L,), 0.5, dtype=np.float32)

    for j in range(L):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        best_thr = 0.5
        best_f1 = -1
        for thr in grid:
            pred = (yp >= thr).astype(int)
            f1 = f1_score(yt, pred, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        thr_vec[j] = best_thr

    return thr_vec


# =====================================================
# Optimizer / Scheduler
# =====================================================
def build_optimizer(model: nn.Module, cfg: Cfg):
    enc_params = list(model.enc.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    return torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr_enc, "weight_decay": cfg.weight_decay},
            {"params": other_params, "lr": cfg.lr_dec, "weight_decay": cfg.weight_decay},
        ]
    )


def build_scheduler(opt, total_steps: int, cfg: Cfg):
    if not cfg.use_scheduler:
        return None

    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


# =====================================================
# Train / Eval Loop
# =====================================================
def run_infer_collect(
    model: nn.Module,
    dl: DataLoader,
    device: str,
    cfg: Cfg,
    l1_to_l2_mask_t: Optional[torch.Tensor] = None,
    apply_hier: bool = False,
):
    model.eval()
    Y1, P1, Y2, P2 = [], [], [], []

    with torch.no_grad():
        for b in dl:
            ids = b["ids"].to(device)
            att = b["att"].to(device)

            y1 = b["L1"].numpy()
            y2 = b["L2"].numpy()

            l1, l2, _ = model(ids, att)

            if apply_hier and cfg.use_hier_constraint and (l1_to_l2_mask_t is not None):
                l2 = apply_hier_constraint_logits(l2, l1, l1_to_l2_mask_t, cfg)

            p1 = torch.sigmoid(l1).cpu().numpy()
            p2 = torch.sigmoid(l2).cpu().numpy()

            Y1.append(y1)
            P1.append(p1)
            Y2.append(y2)
            P2.append(p2)

    return np.vstack(Y1), np.vstack(P1), np.vstack(Y2), np.vstack(P2)


def compute_eccg_reg_loss(aux: dict, cfg: Cfg) -> torch.Tensor:
    if ("eccg_reg_L1" not in aux) or ("eccg_reg_L2" not in aux):
        return torch.tensor(0.0, device=list(aux.values())[0].device if len(aux) > 0 else "cpu")

    reg = aux["eccg_reg_L2"]
    loss = torch.tensor(0.0, device=next(iter(reg.values())).device)
    if cfg.eccg_use_balance_loss:
        loss = loss + cfg.eccg_balance_weight * reg["balance"]
    if cfg.eccg_use_proto_ortho:
        loss = loss + cfg.eccg_proto_ortho_weight * reg["proto_ortho"]
    if cfg.eccg_use_route_entropy:
        loss = loss + cfg.eccg_route_entropy_weight * reg["route_entropy"]
    return loss


def save_ckpt(model, opt, scheduler, epoch, best_score, cfg: Cfg, tag="best.pt"):
    ensure_dir(cfg.ckpt_dir)
    path = os.path.join(cfg.ckpt_dir, tag)
    obj = {
        "epoch": epoch,
        "best_score": best_score,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "cfg": cfg.__dict__,
    }
    torch.save(obj, path)
    print(f"[CKPT] saved -> {path}")


def train():
    cfg = CFG
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] device={device} amp={cfg.use_amp}")

    # Data
    df = pd.read_csv(cfg.csv)
    df[cfg.l1_col] = df[cfg.l1_col].apply(safe_list)
    df[cfg.l2_col] = df[cfg.l2_col].apply(safe_list)
    df[cfg.title_col] = df[cfg.title_col].fillna("")
    df[cfg.abstract_col] = df[cfg.abstract_col].fillna("")

    l1map, l1_list = build_label_map(df[cfg.l1_col])
    l2map, l2_list = build_label_map(df[cfg.l2_col])
    print("L1:", len(l1map), "L2:", len(l2map))

    # Hierarchy mask
    tree = load_l1_l2_tree(cfg.l1_l2_tree_json) if cfg.use_hier_constraint else None
    l1_to_l2_mask_t = None
    if tree is not None:
        m = build_l1_to_l2_allowed_mask(tree, l1_list, l2_list)
        l1_to_l2_mask_t = torch.tensor(m, device=device)
        print(f"[HIER] mask built. allowed_ratio={float(m.mean()):.4f}")

    train_df, val_df, test_df = split_df(df, cfg)

    if os.path.exists(cfg.model_local_dir) or "*" in cfg.model_local_dir:
        snaps = sorted(glob.glob(cfg.model_local_dir), key=os.path.getmtime, reverse=True)
        model_path = snaps[0] if snaps else cfg.model_local_dir
        local_only = bool(snaps)
    else:
        model_path = cfg.model_local_dir
        local_only = False

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
    conf = AutoConfig.from_pretrained(model_path, local_files_only=local_only)
    bert = AutoModel.from_pretrained(model_path, config=conf, local_files_only=local_only)

    ds_train = PaperDS(train_df, tok, l1map, l2map, cfg)
    ds_val = PaperDS(val_df, tok, l1map, l2map, cfg)
    ds_test = PaperDS(test_df, tok, l1map, l2map, cfg)

    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch,
        shuffle=True,
        worker_init_fn=seed_worker,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )
    dl_val = DataLoader(ds_val, batch_size=cfg.eval_batch, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    dl_test = DataLoader(ds_test, batch_size=cfg.eval_batch, shuffle=False, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    model = FusedECCGTFDecoder_v6_2(bert.to(device), cfg, len(l1map), len(l2map)).to(device)

    # Loss
    if cfg.use_asl:
        loss_fn = AsymmetricLossOptimized(cfg.asl_gamma_neg, cfg.asl_gamma_pos, cfg.asl_clip)
        print(f"[LOSS] ASL gamma_neg={cfg.asl_gamma_neg} gamma_pos={cfg.asl_gamma_pos} clip={cfg.asl_clip}")
    else:
        loss_fn = nn.BCEWithLogitsLoss()
        print("[LOSS] BCEWithLogitsLoss")

    # Optimizer & Scheduler
    opt = build_optimizer(model, cfg)
    total_steps = cfg.epochs * len(dl_train)
    scheduler = build_scheduler(opt, total_steps, cfg)
    if scheduler is not None:
        print(f"[SCHED] total_steps={total_steps} warmup_ratio={cfg.warmup_ratio}")

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.startswith("cuda")))

    best_score = -1
    best_epoch = 0
    patience = 0

    best_macro_score = -1.0
    best_macro_epoch = -1

    thr_L1 = 0.5
    thr_L2 = 0.5
    thr_L1_vec = None
    thr_L2_vec = None

    for epoch in range(1, cfg.epochs + 1):
        # Linear ramp-up soft warmup for ECCG (Epoch 1 = 0.0 -> Epoch 5 = 1.0)
        warmup_epochs = 5
        if epoch == 1:
            warmup_alpha = 0.0
            print(f"\n[WARMUP] Epoch {epoch}: ECCG OFF (Baseline Phase). Alpha={warmup_alpha:.2f}")
        elif epoch < warmup_epochs:
            warmup_alpha = (epoch - 1) / (warmup_epochs - 1)
            print(f"\n[WARMUP] Epoch {epoch}: ECCG Ramping Up. Alpha={warmup_alpha:.2f}")
        else:
            warmup_alpha = 1.0
            if epoch == warmup_epochs:
                print(f"\n[WARMUP] Epoch {epoch}: ECCG Fully ON. Alpha={warmup_alpha:.2f}")

        model.train()
        running = 0.0
        for step, b in enumerate(dl_train, 1):
            ids = b["ids"].to(device, non_blocking=True)
            att = b["att"].to(device, non_blocking=True)
            y1 = b["L1"].to(device, non_blocking=True)
            y2 = b["L2"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(cfg.use_amp and device.startswith("cuda"))):
                l1, l2, aux = model(ids, att, warmup_alpha=warmup_alpha)
                loss_main = loss_fn(l1, y1) + loss_fn(l2, y2)
                loss_reg = compute_eccg_reg_loss(aux, cfg) if cfg.use_eccg else torch.tensor(0.0, device=device)
                loss = loss_main + loss_reg

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()

            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            scaler.step(opt)
            scaler.update()

            if scheduler is not None:
                scheduler.step()

            running += float(loss.item())

            if step % 50 == 0:
                avg = running / 50.0
                running = 0.0
                lr0 = opt.param_groups[0]["lr"]
                lr1 = opt.param_groups[1]["lr"]
                print(f"  Step {step}/{len(dl_train)} loss={avg:.4f} lr_enc={lr0:.2e} lr_dec={lr1:.2e} reg={float(loss_reg.item()):.4f}")

        # Validate
        Y1, P1, Y2, P2 = run_infer_collect(
            model, dl_val, device, cfg, l1_to_l2_mask_t=l1_to_l2_mask_t, apply_hier=False
        )

        if cfg.use_threshold_search:
            if cfg.thr_mode == "global":
                thr_L1 = search_threshold_global(Y1, P1, cfg)
                thr_L2 = search_threshold_global(Y2, P2, cfg)
                s1 = eval_scores(Y1, P1, thr_L1)
                s2 = eval_scores(Y2, P2, thr_L2)
                print(f"[VAL-THR][global] thr_L1={thr_L1:.2f} thr_L2={thr_L2:.2f}")
            else:
                thr_L1_vec = search_threshold_per_label(Y1, P1, cfg)
                thr_L2_vec = search_threshold_per_label(Y2, P2, cfg)
                s1 = eval_scores_per_label(Y1, P1, thr_L1_vec)
                s2 = eval_scores_per_label(Y2, P2, thr_L2_vec)
                print("[VAL-THR][per_label] done.")
        else:
            s1 = eval_scores(Y1, P1, 0.5)
            s2 = eval_scores(Y2, P2, 0.5)

        print(f"[VAL-L1] {fmt(s1)}")
        print(f"[VAL-L2] {fmt(s2)}")

        if cfg.use_hier_constraint and (l1_to_l2_mask_t is not None):
            Y1h, P1h, Y2h, P2h = run_infer_collect(
                model, dl_val, device, cfg, l1_to_l2_mask_t=l1_to_l2_mask_t, apply_hier=True
            )
            if cfg.use_threshold_search:
                s2h = eval_scores(Y2h, P2h, thr_L2) if cfg.thr_mode == "global" else eval_scores_per_label(Y2h, P2h, thr_L2_vec)
            else:
                s2h = eval_scores(Y2h, P2h, 0.5)
            print(f"[VAL-L2][HIER] {fmt(s2h)}")

        metric_map = {
            "L1_micro": s1["micro_f1"],
            "L1_macro": s1["macro_f1"],
            "L2_micro": s2["micro_f1"],
            "L2_macro": s2["macro_f1"],
        }
        score = metric_map.get(cfg.ckpt_metric, s2["micro_f1"])

        if score > best_score + 1e-9:
            best_score = score
            best_epoch = epoch
            patience = 0
            print(f"[BEST] epoch={epoch} {cfg.ckpt_metric}={best_score:.4f}")

            if cfg.save_best:
                save_ckpt(model, opt, scheduler, epoch, best_score, cfg, tag="best.pt")
                thr_obj = {
                    "thr_mode": cfg.thr_mode,
                    "thr_L1": thr_L1,
                    "thr_L2": thr_L2,
                    "thr_L1_vec": thr_L1_vec.tolist() if thr_L1_vec is not None else None,
                    "thr_L2_vec": thr_L2_vec.tolist() if thr_L2_vec is not None else None,
                }
                with open(os.path.join(cfg.ckpt_dir, "best_thresholds.json"), "w", encoding="utf-8") as f:
                    json.dump(thr_obj, f, ensure_ascii=False, indent=2)
                print("[CKPT] thresholds saved -> best_thresholds.json")
        else:
            patience += 1
            print(f"[NO-IMPROVE] patience={patience}/{cfg.early_patience}")

        macro_score = s2["macro_f1"]
        if macro_score > best_macro_score + 1e-9:
            best_macro_score = macro_score
            best_macro_epoch = epoch
            print(f"[MACRO-BEST] epoch={epoch} L2_macro={best_macro_score:.4f}")

            if cfg.save_best:
                save_ckpt(model, opt, scheduler, epoch, best_macro_score, cfg, tag="macro_best.pt")
                thr_obj_macro = {
                    "thr_mode": cfg.thr_mode,
                    "thr_L1": thr_L1,
                    "thr_L2": thr_L2,
                    "thr_L1_vec": thr_L1_vec.tolist() if thr_L1_vec is not None else None,
                    "thr_L2_vec": thr_L2_vec.tolist() if thr_L2_vec is not None else None,
                }
                with open(os.path.join(cfg.ckpt_dir, "macro_best_thresholds.json"), "w", encoding="utf-8") as f:
                    json.dump(thr_obj_macro, f, ensure_ascii=False, indent=2)
                print("[CKPT] thresholds saved -> macro_best_thresholds.json")

        if cfg.use_early_stop and patience >= cfg.early_patience:
            print(f"[EARLY-STOP] stop at epoch={epoch}. best_epoch={best_epoch} best_{cfg.ckpt_metric}={best_score:.4f}")
            break

    # Test
    def load_thresholds(thr_path: str):
        thr_L1, thr_L2 = 0.5, 0.5
        thr_L1_vec, thr_L2_vec = None, None

        if os.path.exists(thr_path):
            with open(thr_path, "r", encoding="utf-8") as f:
                thr_obj = json.load(f)

            if thr_obj.get("thr_mode") == "global":
                thr_L1 = float(thr_obj.get("thr_L1", 0.5))
                thr_L2 = float(thr_obj.get("thr_L2", 0.5))
                thr_L1_vec, thr_L2_vec = None, None
            else:
                thr_L1_vec = np.array(thr_obj.get("thr_L1_vec"), dtype=np.float32)
                thr_L2_vec = np.array(thr_obj.get("thr_L2_vec"), dtype=np.float32)

            print(f"[LOAD] thresholds loaded: {os.path.basename(thr_path)} mode={thr_obj.get('thr_mode')}")
        else:
            print(f"[WARN] thresholds not found: {thr_path}, fallback=0.5")

        return thr_L1, thr_L2, thr_L1_vec, thr_L2_vec

    def run_test_for(tag: str, ckpt_name: str, thr_name: str):
        ckpt_path = os.path.join(cfg.ckpt_dir, ckpt_name)
        thr_path = os.path.join(cfg.ckpt_dir, thr_name)

        print("\n==============================")
        print(f"===== TEST [{tag}] =====")
        print(f"ckpt={ckpt_name} thr={thr_name}")
        print("==============================")

        if not os.path.exists(ckpt_path):
            print(f"[SKIP] checkpoint not found: {ckpt_path}")
            return

        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"[LOAD] checkpoint loaded from {ckpt_path}")

        thr_L1, thr_L2, thr_L1_vec, thr_L2_vec = load_thresholds(thr_path)

        print("\n===== TEST (no hier) =====")
        Y1, P1, Y2, P2 = run_infer_collect(
            model, dl_test, device, cfg, l1_to_l2_mask_t=l1_to_l2_mask_t, apply_hier=False
        )

        if cfg.use_threshold_search:
            if cfg.thr_mode == "global":
                s1 = eval_scores(Y1, P1, thr_L1)
                s2 = eval_scores(Y2, P2, thr_L2)
                print(f"[TEST-THR][global] thr_L1={thr_L1:.2f} thr_L2={thr_L2:.2f}")
            else:
                s1 = eval_scores_per_label(Y1, P1, thr_L1_vec)
                s2 = eval_scores_per_label(Y2, P2, thr_L2_vec)
                print("[TEST-THR][per_label] used.")
        else:
            s1 = eval_scores(Y1, P1, 0.5)
            s2 = eval_scores(Y2, P2, 0.5)

        print(f"[TEST-L1] {fmt(s1)}")
        print(f"[TEST-L2] {fmt(s2)}")

        if cfg.use_hier_constraint and (l1_to_l2_mask_t is not None):
            print("\n===== TEST (with hier constraint) =====")
            Y1h, P1h, Y2h, P2h = run_infer_collect(
                model, dl_test, device, cfg, l1_to_l2_mask_t=l1_to_l2_mask_t, apply_hier=True
            )

            if cfg.use_threshold_search:
                s2h = eval_scores(Y2h, P2h, thr_L2) if cfg.thr_mode == "global" else eval_scores_per_label(Y2h, P2h, thr_L2_vec)
            else:
                s2h = eval_scores(Y2h, P2h, 0.5)

            print(f"[TEST-L2][HIER] {fmt(s2h)}")

    run_test_for("best", "best.pt", "best_thresholds.json")
    run_test_for("macro_best", "macro_best.pt", "macro_best_thresholds.json")

    print("\n[Done] v6.2 finished.")


if __name__ == "__main__":
    train()
