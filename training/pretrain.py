"""Train MultiomicsLM on baseline proteomics, baseline metabolomics and repeat metabolomics."""

import argparse
import contextlib
import csv
import gzip
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm


def _amp_autocast(enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast('cuda', enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=True)

def _no_amp():
    try:
        return torch.amp.autocast('cuda', enabled=False)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=False)

def _make_scaler(enabled=True):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)

class Config:
    # Data
    N_PROTEINS = None
    N_METABOLITES = None
    SEMANTIC_DIM = None

    # Protein Clustering
    CLUSTER_RANGE = (2, 10)

    # Architecture
    HIDDEN_DIM = 512
    NUM_HEADS = 8
    DROPOUT = 0.12
    PROTEIN_WITHIN_LAYERS = 4
    PROTEIN_CROSS_LAYERS = 2
    METABOLITE_ENCODER_LAYERS = 4
    FUSION_LAYERS = 2
    MODALITY_DROPOUT = 0.15

    # Training
    BATCH_SIZE = 180
    NUM_EPOCHS = 300
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 0.05
    WARMUP_RATIO = 0.05
    GRADIENT_CLIP = 1.0
    MASK_REPLACE_PROB = 0.8
    MASK_RANDOM_PROB = 0.1

    # Masking schedule
    MASK_RATIO_START = 0.15
    MASK_RATIO_END = 0.30
    MASK_WARMUP_EPOCHS = 60

    # Loss weights
    LAMBDA_PROTEIN_RECON = 3.0
    LAMBDA_METABOLITE_RECON = 1.0
    LAMBDA_CONTRAST = 0.05
    LAMBDA_TEMPORAL = 0.02
    LAMBDA_CROSS_RECON = 0.05
    TEMPERATURE = 0.07
    TEMPORAL_TEMPERATURE = 0.15

    # Balanced Sampling
    TARGET_PROTEIN_RATIO = 0.35

    # Hardware
    DEVICE = "cpu"
    NUM_WORKERS = 0
    PIN_MEMORY = False
    USE_AMP = False

    # Splits
    TRAIN_RATIO = 0.6
    VAL_RATIO = 0.2
    TEST_RATIO = 0.2

    # Checkpointing
    EARLY_STOPPING_PATIENCE = 10
    SAVE_EVERY_N_EPOCHS = 10
    SEED = 42


def setup_logging(output_dir):
    logger = logging.getLogger("multiomicslm.pretraining")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(message)s")
    for handler in (logging.FileHandler(Path(output_dir) / "training.log"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DataProcessor:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger

    def find_optimal_clusters(self, emb):
        lo, hi = self.config.CLUSTER_RANGE
        self.logger.info(f"Searching optimal K in [{lo}, {hi}]...")
        best_score, best_k = -1, lo
        scores = {}
        for k in range(lo, hi + 1):
            km = KMeans(n_clusters=k, random_state=self.config.SEED, n_init=10, max_iter=300)
            labels = km.fit_predict(emb)
            s = silhouette_score(emb, labels)
            avg_size = len(emb) / k
            scores[k] = s
            self.logger.info(f"  K={k:2d}: silhouette={s:.4f}, avg_cluster_size={avg_size:.0f}")
            if s > best_score:
                best_score, best_k = s, k
        self.logger.info(f"  Selected cluster count: K={best_k} (silhouette={best_score:.4f})")
        return best_k, scores

    def cluster_proteins(self, emb, n_clusters):
        self.logger.info(f"Clustering {self.config.N_PROTEINS} proteins into {n_clusters} clusters...")
        km = KMeans(n_clusters=n_clusters, random_state=self.config.SEED, n_init=10, max_iter=300)
        labels = km.fit_predict(emb)
        for c in range(n_clusters):
            self.logger.info(f"  Cluster {c}: {(labels==c).sum()} proteins")
        return labels

    def prepare_data(self, protein_df, metabolite_df, metabolite_repeat_df):
        self.logger.info("Preparing data (vectorized)...")
        protein_cols = [c for c in protein_df.columns if c != 'sample_id']
        metabolite_cols = [c for c in metabolite_df.columns if c != 'sample_id']

        protein_sample_ids = set(protein_df['sample_id'].values)
        metabolite_sample_ids = set(metabolite_df['sample_id'].values)
        repeat_sample_ids = set(metabolite_repeat_df['sample_id'].values)

        both = protein_sample_ids & metabolite_sample_ids
        only_p = protein_sample_ids - metabolite_sample_ids
        only_m = metabolite_sample_ids - protein_sample_ids
        self.logger.info(f"  Both modalities: {len(both):,}")
        self.logger.info(f"  Only protein: {len(only_p):,}")
        self.logger.info(f"  Only metabolite: {len(only_m):,}")
        self.logger.info(f"  Repeat samples: {len(repeat_sample_ids):,}")
        self.logger.info(f"  Repeat ∩ both: {len(repeat_sample_ids & both):,}")

        all_sample_ids = sorted(protein_sample_ids | metabolite_sample_ids)
        sample_id_to_idx = {sample_id: i for i, sample_id in enumerate(all_sample_ids)}
        N = len(all_sample_ids)

        # --- Vectorized protein loading ---
        protein_data = np.full((N, self.config.N_PROTEINS), 0.0, dtype=np.float32)
        protein_mask = np.zeros((N, self.config.N_PROTEINS), dtype=np.float32)
        self.logger.info("  Loading proteins (vectorized)...")
        p_idx_map = np.array([sample_id_to_idx[sample_id] for sample_id in protein_df['sample_id'].values])
        p_vals = protein_df[protein_cols].values.astype(np.float32)
        p_mask_vals = (~np.isnan(p_vals)).astype(np.float32)
        p_vals_clean = np.nan_to_num(p_vals, nan=0.0)
        protein_data[p_idx_map] = p_vals_clean
        protein_mask[p_idx_map] = p_mask_vals
        self.logger.info(f"    Protein: {len(p_idx_map)} samples loaded")

        # --- Vectorized metabolite loading ---
        metabolite_data = np.full((N, self.config.N_METABOLITES), 0.0, dtype=np.float32)
        metabolite_mask = np.zeros((N, self.config.N_METABOLITES), dtype=np.float32)
        self.logger.info("  Loading metabolites (vectorized)...")
        m_idx_map = np.array([sample_id_to_idx[sample_id] for sample_id in metabolite_df['sample_id'].values])
        m_vals = metabolite_df[metabolite_cols].values.astype(np.float32)
        m_mask_vals = (~np.isnan(m_vals)).astype(np.float32)
        m_vals_clean = np.nan_to_num(m_vals, nan=0.0)
        metabolite_data[m_idx_map] = m_vals_clean
        metabolite_mask[m_idx_map] = m_mask_vals
        self.logger.info(f"    Metabolite: {len(m_idx_map)} samples loaded")

        # --- Vectorized repeat loading ---
        self.logger.info("  Loading repeat metabolites (vectorized)...")
        r_vals = metabolite_repeat_df[metabolite_cols].values.astype(np.float32)
        r_sample_ids = metabolite_repeat_df['sample_id'].values
        r_mask_vals = (~np.isnan(r_vals)).astype(np.float32)
        r_vals_clean = np.nan_to_num(r_vals, nan=0.0)
        repeat_data = {}
        for i, sample_id in enumerate(r_sample_ids):
            if sample_id in sample_id_to_idx:
                repeat_data[sample_id_to_idx[sample_id]] = {
                    'values': r_vals_clean[i].copy(),
                    'mask': r_mask_vals[i].copy()
                }
        self.logger.info(f"    Repeat: {len(repeat_data)} samples loaded")

        has_protein = np.array([1.0 if sample_id in protein_sample_ids else 0.0 for sample_id in all_sample_ids], dtype=np.float32)
        has_metabolite = np.array([1.0 if sample_id in metabolite_sample_ids else 0.0 for sample_id in all_sample_ids], dtype=np.float32)
        has_repeat = np.array([1.0 if (sample_id in repeat_sample_ids and sample_id in sample_id_to_idx) else 0.0
                               for sample_id in all_sample_ids], dtype=np.float32)

        self.logger.info(f"  Total samples: {N:,}")
        return {
            'all_sample_ids': all_sample_ids, 'sample_id_to_idx': sample_id_to_idx,
            'protein_data': protein_data, 'protein_mask': protein_mask,
            'metabolite_data': metabolite_data, 'metabolite_mask': metabolite_mask,
            'repeat_data': repeat_data,
            'has_protein': has_protein, 'has_metabolite': has_metabolite, 'has_repeat': has_repeat,
            'protein_cols': protein_cols, 'metabolite_cols': metabolite_cols,
        }

    def normalize_data(self, data_dict, train_indices):
        self.logger.info("Normalizing data...")
        cfg = self.config

        # ---- Step 0: Handle negative metabolite values (rare artifacts) ----
        met_data = data_dict['metabolite_data']
        met_mask = data_dict['metabolite_mask']
        neg_obs = (met_data < 0) & (met_mask > 0)
        n_neg = int(neg_obs.sum())
        n_neg_samples = int(neg_obs.any(axis=1).sum())
        self.logger.info(f"  Metabolite negative observations: {n_neg} in {n_neg_samples} samples → treating as missing")
        met_mask[neg_obs] = 0
        met_data[neg_obs] = 0

        # Handle repeat metabolite negatives
        n_neg_repeat = 0
        for idx in data_dict['repeat_data']:
            rv = data_dict['repeat_data'][idx]['values']
            rm = data_dict['repeat_data'][idx]['mask']
            neg = (rv < 0) & (rm > 0)
            n_neg_repeat += int(neg.sum())
            rm[neg] = 0
            rv[neg] = 0
        self.logger.info(f"  Repeat metabolite negatives: {n_neg_repeat} → treated as missing")

        # ---- Step 1: Protein z-score normalization ----
        tp = data_dict['protein_data'][train_indices]
        tm = data_dict['protein_mask'][train_indices]
        p_means, p_stds = [], []
        for j in range(cfg.N_PROTEINS):
            obs = tp[:, j][tm[:, j] > 0]
            p_means.append(np.mean(obs) if len(obs) > 0 else 0.0)
            p_stds.append(max(np.std(obs), 1e-8) if len(obs) > 0 else 1.0)
        p_means = np.array(p_means, dtype=np.float32)
        p_stds = np.array(p_stds, dtype=np.float32)

        data_dict['protein_data'] = (data_dict['protein_data'] - p_means) / p_stds
        # Zero-out missing protein values after normalization
        data_dict['protein_data'] *= data_dict['protein_mask']

        # ---- Step 2: Metabolite log1p + z-score ----
        # All metabolite values are now >= 0 (negatives removed above)
        data_dict['metabolite_data'] = np.log1p(data_dict['metabolite_data'])
        for idx in data_dict['repeat_data']:
            data_dict['repeat_data'][idx]['values'] = np.log1p(
                data_dict['repeat_data'][idx]['values'])

        td = data_dict['metabolite_data'][train_indices]
        tm2 = data_dict['metabolite_mask'][train_indices]
        m_means, m_stds = [], []
        for j in range(cfg.N_METABOLITES):
            obs = td[:, j][tm2[:, j] > 0]
            m_means.append(np.mean(obs) if len(obs) > 0 else 0.0)
            m_stds.append(max(np.std(obs), 1e-8) if len(obs) > 0 else 1.0)
        m_means = np.array(m_means, dtype=np.float32)
        m_stds = np.array(m_stds, dtype=np.float32)

        data_dict['metabolite_data'] = (data_dict['metabolite_data'] - m_means) / m_stds
        # Zero-out missing metabolite values after normalization
        data_dict['metabolite_data'] *= data_dict['metabolite_mask']

        for idx in data_dict['repeat_data']:
            data_dict['repeat_data'][idx]['values'] = (
                (data_dict['repeat_data'][idx]['values'] - m_means) / m_stds)
            data_dict['repeat_data'][idx]['values'] *= data_dict['repeat_data'][idx]['mask']

        data_dict['protein_means'] = p_means
        data_dict['protein_stds'] = p_stds
        data_dict['metabolite_means'] = m_means
        data_dict['metabolite_stds'] = m_stds
        self.logger.info("  Normalization complete (missing values zeroed).")
        return data_dict


# Dataset & sampler
class MultiModalDataset(Dataset):
    def __init__(self, indices, data_dict, config):
        self.indices = indices
        self.dd = data_dict
        self.config = config

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        out = {
            'idx': torch.tensor(i, dtype=torch.long),
            'protein_values': torch.from_numpy(self.dd['protein_data'][i]),
            'protein_mask': torch.from_numpy(self.dd['protein_mask'][i]),
            'metabolite_values': torch.from_numpy(self.dd['metabolite_data'][i]),
            'metabolite_mask': torch.from_numpy(self.dd['metabolite_mask'][i]),
            'has_protein': torch.tensor(self.dd['has_protein'][i]),
            'has_metabolite': torch.tensor(self.dd['has_metabolite'][i]),
            'has_repeat': torch.tensor(self.dd['has_repeat'][i]),
        }
        if i in self.dd['repeat_data']:
            out['repeat_values'] = torch.from_numpy(self.dd['repeat_data'][i]['values'])
            out['repeat_mask'] = torch.from_numpy(self.dd['repeat_data'][i]['mask'])
        else:
            out['repeat_values'] = torch.zeros(self.config.N_METABOLITES)
            out['repeat_mask'] = torch.zeros(self.config.N_METABOLITES)
        return out


def create_balanced_sampler(data_dict, train_indices, target_ratio, logger):
    """Oversample protein-containing samples so ~target_ratio of each batch has protein."""
    hp = data_dict['has_protein'][train_indices]
    n_prot = hp.sum()
    n_total = len(train_indices)
    actual_ratio = n_prot / n_total

    if actual_ratio >= target_ratio or n_prot == 0:
        logger.info(f"  No oversampling needed (actual ratio {actual_ratio:.2%} >= target {target_ratio:.2%})")
        return None

    w_prot = target_ratio / actual_ratio
    w_no = (1 - target_ratio) / (1 - actual_ratio)
    weights = np.where(hp > 0, w_prot, w_no)
    weights = weights / weights.sum() * len(weights)

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(train_indices),
        replacement=True)

    logger.info(f"  Balanced sampler: actual protein ratio={actual_ratio:.2%}, target={target_ratio:.2%}")
    logger.info(f"  Protein weight={w_prot:.2f}, non-protein weight={w_no:.2f}")
    logger.info(f"  Effective protein samples/epoch: ~{int(n_prot * w_prot):,}")
    return sampler


# Model components
class SemanticGuidedEmbedding(nn.Module):
    def __init__(self, n_features, semantic_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.value_embed = nn.Sequential(
            nn.Linear(1, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, hidden_dim))
        self.semantic_proj = nn.Linear(semantic_dim, hidden_dim)
        self.missing_embed = nn.Embedding(2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, mask, semantic_emb):
        B = values.shape[0]
        v = self.value_embed(values.unsqueeze(-1))
        s = self.semantic_proj(semantic_emb).unsqueeze(0).expand(B, -1, -1)
        m = self.missing_embed(mask.long())
        return self.dropout(self.layer_norm(v + s + m))


class ProteinEncoder(nn.Module):
    """Hierarchical protein encoder preserving per-protein features."""
    def __init__(self, n_proteins, n_clusters, hidden_dim, n_heads,
                 n_within_layers, n_cross_layers, dropout):
        super().__init__()
        self.n_proteins = n_proteins
        self.n_clusters = n_clusters
        self.hidden_dim = hidden_dim

        wl = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.within_encoder = nn.TransformerEncoder(wl, num_layers=n_within_layers)

        self.cluster_queries = nn.Parameter(torch.randn(n_clusters, 1, hidden_dim) * 0.02)
        self.cluster_pool = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.cluster_norm = nn.LayerNorm(hidden_dim)

        cl = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.cross_encoder = nn.TransformerEncoder(cl, num_layers=n_cross_layers)

        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

        self.protein_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(dropout))

        self.cls_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.cls_pool = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.cls_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    @staticmethod
    def _safe_mask(m):
        """Prevent all-True masks which cause NaN in attention."""
        return m.masked_fill(m.all(dim=1, keepdim=True), False)

    def forward(self, protein_emb, protein_mask, cluster_labels, cidx_list, has_protein):
        B = protein_emb.shape[0]
        device = protein_emb.device

        cluster_outputs = []
        reorder_indices = []
        cluster_summaries = []

        for c in range(self.n_clusters):
            ci = cidx_list[c]
            if len(ci) == 0:
                cluster_summaries.append(torch.zeros(B, self.hidden_dim, device=device))
                continue

            cf = protein_emb[:, ci, :]
            cm = protein_mask[:, ci]
            am = self._safe_mask(cm == 0)

            co = self.within_encoder(cf, src_key_padding_mask=am)
            cluster_outputs.append(co)
            reorder_indices.append(ci)

            q = self.cluster_queries[c].unsqueeze(0).expand(B, -1, -1)
            cs, _ = self.cluster_pool(q, co, co, key_padding_mask=am)
            cluster_summaries.append(self.cluster_norm(cs.squeeze(1)))

        all_f = torch.cat(cluster_outputs, dim=1)
        all_i = torch.cat(reorder_indices, dim=0)
        sort_order = torch.argsort(all_i)
        enhanced = all_f[:, sort_order, :]

        cr = torch.stack(cluster_summaries, dim=1)
        cc = self.cross_encoder(cr)

        ctx = self.context_proj(cc[:, cluster_labels, :])
        enhanced = enhanced + ctx
        enhanced = enhanced + self.protein_ffn(enhanced)

        cq = self.cls_query.expand(B, -1, -1)
        pm = self._safe_mask(protein_mask == 0)
        no_p = (has_protein == 0).unsqueeze(1).expand(-1, self.n_proteins)
        pm = pm | no_p
        pm = self._safe_mask(pm)
        cls_out, _ = self.cls_pool(cq, enhanced, enhanced, key_padding_mask=pm)
        sample_repr = self.out_proj(self.cls_norm(cls_out.squeeze(1)))

        return enhanced, sample_repr


class MetaboliteEncoder(nn.Module):
    def __init__(self, n_metabolites, hidden_dim, n_heads, n_layers, dropout):
        super().__init__()
        self.n_metabolites = n_metabolites
        el = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(el, num_layers=n_layers)
        self.cls_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.cls_pool = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.cls_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, metabolite_emb, metabolite_mask, has_metabolite):
        B = metabolite_emb.shape[0]
        am = (metabolite_mask == 0)
        no_met = (has_metabolite == 0).unsqueeze(1).expand(-1, self.n_metabolites)
        am = am | no_met
        am = am.masked_fill(am.all(dim=1, keepdim=True), False)

        features = self.encoder(metabolite_emb, src_key_padding_mask=am)
        cq = self.cls_query.expand(B, -1, -1)
        cls_out, _ = self.cls_pool(cq, features, features, key_padding_mask=am)
        sample_repr = self.out_proj(self.cls_norm(cls_out.squeeze(1)))
        return features, sample_repr


class CrossModalFusion(nn.Module):
    """Additive gated cross-modal fusion with separate paths for unpaired inputs."""
    def __init__(self, hidden_dim, n_heads, n_layers, dropout, modality_dropout=0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modality_dropout = modality_dropout
        self.n_layers = n_layers

        self.p2m_attn = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_layers)])
        self.p2m_norm = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.p2m_ffn = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim*4),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim*4, hidden_dim), nn.Dropout(dropout)
        ) for _ in range(n_layers)])

        self.m2p_attn = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_layers)])
        self.m2p_norm = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.m2p_ffn = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim*4),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim*4, hidden_dim), nn.Dropout(dropout)
        ) for _ in range(n_layers)])

        self.protein_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.metabolite_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        nn.init.constant_(self.protein_gate[0].bias, -1.5)
        nn.init.constant_(self.metabolite_gate[0].bias, -1.5)

        self.fuse_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, protein_repr, metabolite_repr, has_protein, has_metabolite):
        B = protein_repr.shape[0]; device = protein_repr.device
        has_both = has_protein * has_metabolite

        if self.training and self.modality_dropout > 0:
            drop = torch.rand(B, device=device) < self.modality_dropout
            eff_both = has_both.clone()
            eff_both[drop & (has_both > 0)] = 0.0
        else:
            eff_both = has_both
        mask3 = eff_both.unsqueeze(1).unsqueeze(2)

        p = protein_repr.unsqueeze(1)
        m = metabolite_repr.unsqueeze(1)

        for i in range(self.n_layers):
            pc, _ = self.p2m_attn[i](p, m, m)
            p = self.p2m_norm[i](p + pc * mask3)
            p = p + self.p2m_ffn[i](p) * mask3
            mc, _ = self.m2p_attn[i](m, p, p)
            m = self.m2p_norm[i](m + mc * mask3)
            m = m + self.m2p_ffn[i](m) * mask3

        p = p.squeeze(1); m = m.squeeze(1)

        cross_p = p - protein_repr
        cross_m = m - metabolite_repr
        protein_enriched = protein_repr + self.protein_gate(cross_p) * cross_p * eff_both.unsqueeze(1)
        metabolite_enriched = metabolite_repr + self.metabolite_gate(cross_m) * cross_m * eff_both.unsqueeze(1)

        fused = self.fuse_proj(torch.cat([protein_enriched, metabolite_enriched], dim=-1))
        only_p = has_protein * (1 - has_metabolite)
        only_m = (1 - has_protein) * has_metabolite
        fused = (fused * has_both.unsqueeze(1) +
                 protein_enriched * only_p.unsqueeze(1) +
                 metabolite_enriched * only_m.unsqueeze(1))

        return protein_enriched, metabolite_enriched, fused


class ContrastiveHead(nn.Module):
    def __init__(self, hidden_dim, proj_dim=256, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, proj_dim))

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1)


# Main model
class MultiModalPretrainModel(nn.Module):
    def __init__(self, config, protein_sem_emb, metabolite_sem_emb, cluster_labels, n_clusters):
        super().__init__()
        self.config = config
        self.n_clusters = n_clusters
        H = config.HIDDEN_DIM

        self.register_buffer('protein_sem_emb', protein_sem_emb)
        self.register_buffer('metabolite_sem_emb', metabolite_sem_emb)
        self.register_buffer('cluster_labels', cluster_labels)
        self._n_cidx = n_clusters
        for c in range(n_clusters):
            cl_np = cluster_labels.numpy() if torch.is_tensor(cluster_labels) else cluster_labels
            idx = torch.from_numpy((np.array(cl_np) == c).nonzero()[0]).long()
            self.register_buffer(f'cidx_{c}', idx)

        self.protein_embed = SemanticGuidedEmbedding(config.N_PROTEINS, config.SEMANTIC_DIM, H, config.DROPOUT)
        self.metabolite_embed = SemanticGuidedEmbedding(config.N_METABOLITES, config.SEMANTIC_DIM, H, config.DROPOUT)
        self.modality_type_embed = nn.Embedding(2, H)

        self.protein_encoder = ProteinEncoder(
            config.N_PROTEINS, n_clusters, H, config.NUM_HEADS,
            config.PROTEIN_WITHIN_LAYERS, config.PROTEIN_CROSS_LAYERS, config.DROPOUT)
        self.metabolite_encoder = MetaboliteEncoder(
            config.N_METABOLITES, H, config.NUM_HEADS,
            config.METABOLITE_ENCODER_LAYERS, config.DROPOUT)

        self.fusion = CrossModalFusion(
            H, config.NUM_HEADS, config.FUSION_LAYERS, config.DROPOUT, config.MODALITY_DROPOUT)

        # Per-feature reconstruction heads
        self.protein_recon_head = nn.Sequential(
            nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Dropout(config.DROPOUT), nn.Linear(H, 1))
        self.metabolite_recon_head = nn.Sequential(
            nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Dropout(config.DROPOUT), nn.Linear(H, 1))

        # Cross-modal prediction head: P→M only (protein_repr → metabolite values)
        self.cross_metabolite_head = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H), nn.GELU(), nn.Dropout(config.DROPOUT),
            nn.Linear(H, config.N_METABOLITES))

        # Contrastive heads
        self.protein_contrast = ContrastiveHead(H, dropout=config.DROPOUT)
        self.metabolite_contrast = ContrastiveHead(H, dropout=config.DROPOUT)

    def _get_cidx_list(self):
        return [getattr(self, f'cidx_{c}') for c in range(self._n_cidx)]

    def forward(self, protein_values, protein_mask, metabolite_values, metabolite_mask,
                has_protein, has_metabolite):
        B = protein_values.shape[0]; device = protein_values.device
        cfg = self.config

        p_emb = self.protein_embed(protein_values, protein_mask, self.protein_sem_emb)
        m_emb = self.metabolite_embed(metabolite_values, metabolite_mask, self.metabolite_sem_emb)
        p_emb = p_emb + self.modality_type_embed(torch.zeros(B, cfg.N_PROTEINS, dtype=torch.long, device=device))
        m_emb = m_emb + self.modality_type_embed(torch.ones(B, cfg.N_METABOLITES, dtype=torch.long, device=device))

        cidx_list = self._get_cidx_list()
        enhanced_p, p_sample = self.protein_encoder(
            p_emb, protein_mask, self.cluster_labels, cidx_list, has_protein)
        m_features, m_sample = self.metabolite_encoder(m_emb, metabolite_mask, has_metabolite)

        p_enriched, m_enriched, fused = self.fusion(p_sample, m_sample, has_protein, has_metabolite)

        with _no_amp():
            ep = enhanced_p.float() + p_enriched.float().unsqueeze(1)
            protein_pred = self.protein_recon_head(ep).squeeze(-1)
            mf = m_features.float() + m_enriched.float().unsqueeze(1)
            metabolite_pred = self.metabolite_recon_head(mf).squeeze(-1)
            # Cross-modal: P→M (protein_repr predicts metabolite values)
            cross_metabolite_pred = self.cross_metabolite_head(p_sample.float())

        p_proj = self.protein_contrast(p_sample)
        m_proj = self.metabolite_contrast(m_sample)

        return {
            'protein_pred': protein_pred,
            'metabolite_pred': metabolite_pred,
            'cross_metabolite_pred': cross_metabolite_pred,
            'protein_sample_repr': p_sample,
            'metabolite_sample_repr': m_sample,
            'protein_enriched': p_enriched,
            'metabolite_enriched': m_enriched,
            'fused_repr': fused,
            'protein_proj': p_proj,
            'metabolite_proj': m_proj,
        }

class MultiModalLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def recon_loss(self, pred, target, obs_mask, recon_mask):
        pred = pred.float(); target = target.float()
        valid = obs_mask.float() * recon_mask.float()
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device), {}
        vp = pred[valid > 0]; vt = target[valid > 0]
        loss = F.mse_loss(vp, vt)
        with torch.no_grad():
            mse = loss.item()
            mae = F.l1_loss(vp, vt).item()
            ss_res = ((vt - vp)**2).sum().item()
            ss_tot = ((vt - vt.mean())**2).sum().item()
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            try:
                pr, _ = pearsonr(vp.cpu().numpy(), vt.cpu().numpy())
            except Exception:
                pr = 0.0
            if np.isnan(pr): pr = 0.0
        return loss, {'mse': mse, 'mae': mae, 'r2': r2, 'pearson': pr, 'n': int(valid.sum().item())}

    def cross_modal_loss(self, pred, target, obs_mask, has_both):
        """Cross-modal prediction loss: P→M direction only."""
        pred = pred.float(); target = target.float()
        valid = obs_mask.float() * has_both.unsqueeze(1)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device), {}
        vp = pred[valid > 0]; vt = target[valid > 0]
        loss = F.mse_loss(vp, vt)
        with torch.no_grad():
            ss_res = ((vt - vp)**2).sum().item()
            ss_tot = ((vt - vt.mean())**2).sum().item()
            r2 = 1 - ss_res / (ss_tot + 1e-8)
        return loss, {'mse': loss.item(), 'r2': r2}

    def contrastive_loss(self, z1, z2, valid_mask, temperature):
        z1 = z1.float(); z2 = z2.float()
        if valid_mask.sum() < 2:
            return torch.tensor(0.0, device=z1.device)
        z1 = z1[valid_mask.bool()]; z2 = z2[valid_mask.bool()]
        sim = torch.matmul(z1, z2.T) / temperature
        labels = torch.arange(z1.shape[0], device=z1.device)
        return (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels)) / 2

    def forward(self, outputs, batch, p_rm, m_rm, repeat_outputs=None):
        losses, metrics = {}, {}
        cfg = self.config

        # Masked reconstruction losses
        pl, pm_ = self.recon_loss(outputs['protein_pred'], batch['protein_values'], batch['protein_mask'], p_rm)
        losses['protein_recon'] = pl; metrics['protein'] = pm_

        ml, mm_ = self.recon_loss(outputs['metabolite_pred'], batch['metabolite_values'], batch['metabolite_mask'], m_rm)
        losses['metabolite_recon'] = ml; metrics['metabolite'] = mm_

        losses['recon'] = cfg.LAMBDA_PROTEIN_RECON * pl + cfg.LAMBDA_METABOLITE_RECON * ml

        # Cross-modal prediction loss: P→M only
        has_both = batch['has_protein'] * batch['has_metabolite']
        cross_ml, cross_mm = self.cross_modal_loss(
            outputs['cross_metabolite_pred'], batch['metabolite_values'], batch['metabolite_mask'], has_both)
        losses['cross_metabolite'] = cross_ml
        losses['cross_recon'] = cross_ml
        metrics['cross_metabolite'] = cross_mm

        # Contrastive loss
        losses['contrast'] = self.contrastive_loss(
            outputs['protein_proj'], outputs['metabolite_proj'], has_both, cfg.TEMPERATURE)

        # Temporal contrastive loss
        if repeat_outputs is not None and batch['has_repeat'].sum() > 1:
            losses['temporal'] = self.contrastive_loss(
                outputs['metabolite_proj'], repeat_outputs['metabolite_proj'],
                batch['has_repeat'], cfg.TEMPORAL_TEMPERATURE)
        else:
            losses['temporal'] = torch.tensor(0.0, device=pl.device)

        losses['total'] = (losses['recon']
                           + cfg.LAMBDA_CONTRAST * losses['contrast']
                           + cfg.LAMBDA_TEMPORAL * losses['temporal']
                           + cfg.LAMBDA_CROSS_RECON * losses['cross_recon'])
        return {'losses': losses, 'metrics': metrics}


# Masking
def create_recon_mask(obs_mask, mask_ratio, device):
    return ((torch.rand_like(obs_mask) < mask_ratio) & (obs_mask > 0)).float()

def apply_mask(values, obs_mask, recon_mask, replace_prob=0.8, random_prob=0.1):
    mv = values.clone(); mo = obs_mask.clone()
    pos = recon_mask > 0; r = torch.rand_like(values)
    rep = pos & (r < replace_prob)
    mv[rep] = 0; mo[rep] = 0
    rnd = pos & ~rep & (r < replace_prob + random_prob)
    mv[rnd] = torch.randn_like(mv[rnd])
    return mv, mo


# Trainer
class Trainer:
    def __init__(self, model, train_loader, val_loader, config, logger, output_dir):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.logger = logger
        self.output_dir = output_dir
        self.device = torch.device(config.DEVICE)

        self.criterion = MultiModalLoss(config)
        self.optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
        total_steps = len(train_loader) * config.NUM_EPOCHS
        self.scheduler = OneCycleLR(
            self.optimizer, max_lr=config.LEARNING_RATE,
            total_steps=total_steps, pct_start=config.WARMUP_RATIO, anneal_strategy='cos')
        self.scaler = _make_scaler(config.USE_AMP)

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.H = defaultdict(list)

    def get_mask_ratio(self, epoch):
        """Curriculum mask ratio: linearly increase from START to END over WARMUP epochs."""
        cfg = self.config
        if epoch < cfg.MASK_WARMUP_EPOCHS:
            ratio = cfg.MASK_RATIO_START + (cfg.MASK_RATIO_END - cfg.MASK_RATIO_START) * epoch / cfg.MASK_WARMUP_EPOCHS
        else:
            ratio = cfg.MASK_RATIO_END
        return ratio

    def _run_epoch(self, loader, epoch, training=True):
        self.model.train(training)

        # Dynamic mask ratio for training; fixed (end) for validation
        if training:
            mask_ratio = self.get_mask_ratio(epoch)
        else:
            mask_ratio = self.config.MASK_RATIO_END

        totals = defaultdict(float)
        mt = {'protein': defaultdict(float), 'metabolite': defaultdict(float),
              'cross_metabolite': defaultdict(float)}
        n_batches = 0
        n_with_protein = 0
        tag = "Train" if training else "Val"
        pbar = tqdm(loader, desc=f"Ep {epoch+1}/{self.config.NUM_EPOCHS} [{tag}] mask={mask_ratio:.2f}")

        for batch in pbar:
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

            n_with_protein += (batch['has_protein'].sum().item())

            p_rm = create_recon_mask(batch['protein_mask'], mask_ratio, self.device)
            m_rm = create_recon_mask(batch['metabolite_mask'], mask_ratio, self.device)
            mp, mpo = apply_mask(batch['protein_values'], batch['protein_mask'], p_rm,
                                 self.config.MASK_REPLACE_PROB, self.config.MASK_RANDOM_PROB)
            mm, mmo = apply_mask(batch['metabolite_values'], batch['metabolite_mask'], m_rm,
                                 self.config.MASK_REPLACE_PROB, self.config.MASK_RANDOM_PROB)

            with _amp_autocast(self.config.USE_AMP):
                outputs = self.model(mp, mpo, mm, mmo, batch['has_protein'], batch['has_metabolite'])
                repeat_outputs = None
                if batch['has_repeat'].sum() > 1:
                    r_rm = create_recon_mask(batch['repeat_mask'], mask_ratio, self.device)
                    mr, mro = apply_mask(batch['repeat_values'], batch['repeat_mask'], r_rm,
                                         self.config.MASK_REPLACE_PROB, self.config.MASK_RANDOM_PROB)
                    repeat_outputs = self.model(mp, mpo, mr, mro, batch['has_protein'], batch['has_repeat'])
                result = self.criterion(outputs, batch, p_rm, m_rm, repeat_outputs)

            if training:
                self.optimizer.zero_grad()
                self.scaler.scale(result['losses']['total']).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()

            for k, v in result['losses'].items():
                totals[k] += v.item()
            for mod in mt:
                for mk, mv in result['metrics'].get(mod, {}).items():
                    mt[mod][mk] += mv
            n_batches += 1

            pbar.set_postfix({
                'loss': f"{result['losses']['total'].item():.4f}",
                'p_r2': f"{result['metrics'].get('protein', {}).get('r2', 0):.3f}",
                'm_r2': f"{result['metrics'].get('metabolite', {}).get('r2', 0):.3f}",
            })

        for k in totals: totals[k] /= max(n_batches, 1)
        for mod in mt:
            for mk in mt[mod]: mt[mod][mk] /= max(n_batches, 1)

        protein_ratio = n_with_protein / max(n_batches * self.config.BATCH_SIZE, 1)
        return dict(totals), {k: dict(v) for k, v in mt.items()}, protein_ratio, mask_ratio

    def save_checkpoint(self, epoch, is_best=False):
        ckpt_dir = os.path.join(self.output_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        sd = self.model.state_dict()

        torch.save(sd, os.path.join(ckpt_dir, 'model_weights_latest.pt'))

        ckpt = {'epoch': epoch, 'model_state_dict': sd,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_val_loss': self.best_val_loss}
        torch.save(ckpt, os.path.join(ckpt_dir, 'checkpoint_latest.pt'))

        if is_best:
            torch.save(sd, os.path.join(ckpt_dir, 'model_weights_best.pt'))
            torch.save(ckpt, os.path.join(ckpt_dir, 'checkpoint_best.pt'))
            self.logger.info(f"  Best model saved (epoch {epoch+1})")

        if (epoch + 1) % self.config.SAVE_EVERY_N_EPOCHS == 0:
            torch.save(sd, os.path.join(ckpt_dir, f'model_weights_ep{epoch+1}.pt'))

    def _update_history(self, epoch, tl, tm, vl, vm, lr, tp_ratio, vp_ratio, train_mask_ratio):
        H = self.H
        H['epoch'].append(epoch + 1); H['lr'].append(lr)
        H['train_protein_ratio'].append(tp_ratio)
        H['val_protein_ratio'].append(vp_ratio)
        H['mask_ratio'].append(train_mask_ratio)
        for pref, losses in [('train', tl), ('val', vl)]:
            for k, v in losses.items():
                H[f'{pref}_{k}'].append(v)
        for pref, metrics in [('train', tm), ('val', vm)]:
            for mod in ['protein', 'metabolite', 'cross_metabolite']:
                fields = ("mse", "r2") if mod == "cross_metabolite" else ("mse", "mae", "r2", "pearson", "n")
                for field in fields:
                    value = metrics.get(mod, {}).get(field)
                    H[f"{pref}_{mod}_{field}"].append(value)


    def save_metrics(self):
        mdir = os.path.join(self.output_dir, 'metrics')
        os.makedirs(mdir, exist_ok=True)
        pd.DataFrame(dict(self.H)).to_csv(os.path.join(mdir, 'training_metrics.csv'), index=False)
        with open(os.path.join(mdir, 'training_metrics.json'), 'w') as f:
            json.dump(dict(self.H), f, indent=2, default=str)

    def train(self):
        self.logger.info("Starting training...")
        self.logger.info(f"  Epochs: {self.config.NUM_EPOCHS}, Batch: {self.config.BATCH_SIZE}")
        self.logger.info(f"  LR: {self.config.LEARNING_RATE}")
        self.logger.info(f"  Weights: protein={self.config.LAMBDA_PROTEIN_RECON}, "
                         f"metabolite={self.config.LAMBDA_METABOLITE_RECON}, "
                         f"contrast={self.config.LAMBDA_CONTRAST}, "
                         f"temporal={self.config.LAMBDA_TEMPORAL}, "
                         f"cross_P→M={self.config.LAMBDA_CROSS_RECON}")
        self.logger.info(f"  Modality dropout: {self.config.MODALITY_DROPOUT}")
        self.logger.info(f"  Target protein ratio: {self.config.TARGET_PROTEIN_RATIO}")
        self.logger.info(f"  Dynamic mask: {self.config.MASK_RATIO_START:.2f} → {self.config.MASK_RATIO_END:.2f} "
                         f"over {self.config.MASK_WARMUP_EPOCHS} epochs")
        self.logger.info(f"  Train/Val: {len(self.train_loader.dataset)}/{len(self.val_loader.dataset)}")

        for epoch in range(self.config.NUM_EPOCHS):
            tl, tm, tp_ratio, train_mask_ratio = self._run_epoch(self.train_loader, epoch, training=True)
            with torch.no_grad():
                vl, vm, vp_ratio, _ = self._run_epoch(self.val_loader, epoch, training=False)

            self.train_losses.append(tl['total'])
            self.val_losses.append(vl['total'])
            lr = self.scheduler.get_last_lr()[0]
            self._update_history(epoch, tl, tm, vl, vm, lr, tp_ratio, vp_ratio, train_mask_ratio)

            self.logger.info(
                f"Epoch {epoch+1}/{self.config.NUM_EPOCHS} - "
                f"Train: {tl['total']:.4f} | Val: {vl['total']:.4f} | LR: {lr:.2e} | "
                f"Mask: {train_mask_ratio:.2f} | P_ratio: {tp_ratio:.1%}")
            is_best = vl['total'] < self.best_val_loss
            if is_best:
                self.best_val_loss = vl['total']
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self.save_checkpoint(epoch, is_best)

            if self.patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break

        self.logger.info(f"Training complete. Best validation loss: {self.best_val_loss:.4f}")
        self.save_metrics()




def read_assay_table(path, ordered_names):
    """Align a raw assay table to the corresponding rows of the semantic input."""
    compressed = path.suffix.lower() == ".gz"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    normalized = [name.strip().casefold() for name in header]
    if "eid" in normalized:
        if "sample_id" in normalized:
            raise ValueError(f"{path.name} contains two identifier columns")
        normalized[normalized.index("eid")] = "sample_id"
    expected = ["sample_id", *(name.strip().casefold() for name in ordered_names)]
    if len(expected) != len(set(expected)):
        raise ValueError(f"Repeated assay name or reserved sample_id field in schema for {path.name}")
    if len(normalized) != len(expected) or set(normalized) != set(expected):
        raise ValueError(f"{path.name} must contain sample_id and exactly the assays in the supplied schema")

    id_column = header[normalized.index("sample_id")]
    missing = {name: ["", "NA", "N/A", "NaN", "nan"] for name in header if name != id_column}
    frame = pd.read_csv(path, encoding="utf-8-sig", compression="gzip" if compressed else None,
                        dtype={id_column: str}, keep_default_na=False, na_values=missing)
    frame.rename(columns=dict(zip(header, normalized)), inplace=True)
    frame = frame.reindex(columns=expected, copy=False)
    frame.columns = ["sample_id", *ordered_names]
    ids = frame["sample_id"].str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or repeated sample identifier in {path.name}")
    frame["sample_id"] = ids
    for name in ordered_names:
        values = pd.to_numeric(frame[name], errors="raise")
        if np.isinf(values.to_numpy()).any():
            raise ValueError(f"Infinite measurement in {path.name}: {name}")
        if not pd.api.types.is_numeric_dtype(frame[name]):
            frame[name] = values
    return frame


def read_semantics(path, names):
    values = np.load(path, allow_pickle=False)
    if (values.ndim != 2 or values.shape[0] != len(names) or values.shape[1] < 1
            or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all()):
        raise ValueError(f"Expected one finite floating-point semantic vector per named assay in {path.name}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein-csv", required=True, type=Path, help="Baseline signed protein NPX")
    parser.add_argument("--metabolite-csv", required=True, type=Path, help="Baseline metabolite concentrations")
    parser.add_argument("--repeat-csv", type=Path, help="Optional repeat metabolite concentrations")
    parser.add_argument("--protein-semantics", required=True, type=Path, help="Protein semantic array (.npy)")
    parser.add_argument("--metabolite-semantics", required=True, type=Path, help="Metabolite semantic array (.npy)")
    parser.add_argument("--feature-schema", required=True, type=Path, help="Ordered names for the semantic arrays (.json)")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers")
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--hidden-dim", type=int, default=Config.HIDDEN_DIM)
    parser.add_argument("--attention-heads", type=int, default=Config.NUM_HEADS)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_dim, args.attention_heads) < 1 or args.workers < 0:
        parser.error("Epochs, batch size, hidden width and head count must be positive. Workers must be nonnegative.")
    if args.hidden_dim % args.attention_heads:
        parser.error("Hidden width must be divisible by the number of attention heads.")

    config = Config()
    if not 0 <= args.seed < 2**32:
        parser.error("The random seed must be in [0, 4294967295].")
    config.SEED = args.seed
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("Choose a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small run.")
    config.DEVICE, config.NUM_WORKERS = str(device), args.workers
    config.USE_AMP = config.PIN_MEMORY = device.type == "cuda"
    config.NUM_EPOCHS, config.BATCH_SIZE = args.epochs, args.batch_size
    config.HIDDEN_DIM, config.NUM_HEADS = args.hidden_dim, args.attention_heads

    schema = json.loads(args.feature_schema.read_text(encoding="utf-8"))
    assays = []
    for key in ("protein_features", "metabolite_features"):
        names = schema.get(key)
        if not isinstance(names, list) or not names or not all(isinstance(name, str) and name.strip() for name in names):
            parser.error(f"{key} must be a nonempty ordered array of assay names.")
        assays.append(names)
    protein_names, metabolite_names = assays
    p_sem = read_semantics(args.protein_semantics, protein_names)
    m_sem = read_semantics(args.metabolite_semantics, metabolite_names)
    if p_sem.shape[1] != m_sem.shape[1]:
        parser.error("The protein and metabolite embeddings must have the same width.")
    config.N_PROTEINS, config.N_METABOLITES, config.SEMANTIC_DIM = len(protein_names), len(metabolite_names), p_sem.shape[1]
    if config.N_PROTEINS <= config.CLUSTER_RANGE[1]:
        parser.error("The protein cluster search requires at least 11 proteins.")

    protein_df = read_assay_table(args.protein_csv, protein_names)
    metabolite_df = read_assay_table(args.metabolite_csv, metabolite_names)
    repeat_df = read_assay_table(args.repeat_csv, metabolite_names) if args.repeat_csv else metabolite_df.iloc[:0]
    if protein_df.empty or metabolite_df.empty:
        parser.error("Both baseline files must contain participants.")
    args.output.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(args.output)
    set_seed(config.SEED)
    processor = DataProcessor(config, logger)
    best_k, scores = processor.find_optimal_clusters(p_sem)
    cluster_labels = processor.cluster_proteins(p_sem, best_k)
    pd.DataFrame({"k": list(scores), "sil": list(scores.values())}).to_csv(args.output / "cluster_scores.csv", index=False)

    data = processor.prepare_data(protein_df, metabolite_df, repeat_df)
    n = len(data["all_sample_ids"])
    indices = np.arange(n)
    np.random.shuffle(indices)
    n_test, n_val = int(n * config.TEST_RATIO), int(n * config.VAL_RATIO)
    train_idx = indices[:n - n_val - n_test]
    val_idx = indices[n - n_val - n_test:n - n_test]
    test_idx = indices[n - n_test:]
    if not n_val or not n_test or len(train_idx) < config.BATCH_SIZE:
        parser.error("The training split must contain a full batch and both held-out splits must contain participants.")
    if len(train_idx) // config.BATCH_SIZE * config.NUM_EPOCHS * config.WARMUP_RATIO == 1:
        parser.error("This batch size and epoch count give a zero-length OneCycle warm-up phase. Adjust either setting.")
    for name, group in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        np.save(args.output / f"{name}_indices.npy", group)
        ids = [data["all_sample_ids"][i] for i in group]
        pd.DataFrame({"sample_id": ids}).to_csv(args.output / f"{name}_sample_ids.csv", index=False)
    data = processor.normalize_data(data, train_idx)
    for name in ("protein_means", "protein_stds", "metabolite_means", "metabolite_stds"):
        np.save(args.output / f"{name}.npy", data[name])
    np.save(args.output / "cluster_labels.npy", cluster_labels)
    run_config = {key: getattr(config, key) for key in dir(config) if key.isupper()}
    (args.output / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    (args.output / "feature_schema.json").write_text(json.dumps(dict(zip(("protein_features", "metabolite_features"), assays)), indent=2) + "\n")
    train_ds = MultiModalDataset(train_idx, data, config)
    val_ds = MultiModalDataset(val_idx, data, config)
    sampler = create_balanced_sampler(data, train_idx, config.TARGET_PROTEIN_RATIO, logger)
    loader_options = dict(batch_size=config.BATCH_SIZE, num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
    train_loader = DataLoader(train_ds, sampler=sampler, shuffle=sampler is None, drop_last=True, **loader_options)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)

    model = MultiModalPretrainModel(config, torch.from_numpy(p_sem).float(), torch.from_numpy(m_sem).float(),
                                    torch.from_numpy(cluster_labels).long(), best_k).to(device)
    logger.info("Pretraining with %s trainable parameters", f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    trainer = Trainer(model, train_loader, val_loader, config, logger, args.output)
    trainer.train()


if __name__ == "__main__":
    main()
