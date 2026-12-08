"""MultiomicsLM encoders, molecular prediction heads and downstream representations."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _no_amp():
    return torch.autocast(device_type="cuda", enabled=False) if torch.cuda.is_available() else nullcontext()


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
    """Gated cross-modal fusion for paired and single-assay inputs."""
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


# ============================================================================
# MAIN MODEL (exact pretrained checkpoint schema)
# ============================================================================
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

    def extract_features(self, protein_values, protein_mask, metabolite_values, metabolite_mask,
                         has_protein, has_metabolite, mode='fused'):
        with torch.no_grad():
            out = self.forward(protein_values, protein_mask, metabolite_values, metabolite_mask,
                               has_protein, has_metabolite)
        key_map = {'fused': 'fused_repr', 'protein_only': 'protein_sample_repr',
                   'metabolite_only': 'metabolite_sample_repr',
                   'protein_enriched': 'protein_enriched', 'metabolite_enriched': 'metabolite_enriched'}
        return out[key_map.get(mode, 'fused_repr')]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_pretrained(pretrain_dir, checkpoint=None, init_mode='pretrained'):
    """Load the encoder parameters and validate the fixed feature coordinates.

    Random initialization keeps the semantic inputs and protein groups fixed.
    """
    pretrain_dir = Path(pretrain_dir)
    checkpoint = Path(checkpoint or pretrain_dir / 'checkpoints/model_weights_best.pt')
    cfg_dict = json.loads((pretrain_dir / 'config.json').read_text())
    cfg = SimpleNamespace(**cfg_dict)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    required = ['protein_sem_emb', 'metabolite_sem_emb', 'cluster_labels']
    for key in required:
        if key not in state:
            raise ValueError(f'Checkpoint is missing feature buffer {key}')
    clusters = state['cluster_labels'].long().cpu()
    if clusters.shape != (cfg.N_PROTEINS,):
        raise ValueError('Protein cluster labels differ from the configured feature count')
    external_labels = pretrain_dir / 'cluster_labels.npy'
    if external_labels.is_file() and not np.array_equal(clusters.numpy(), np.load(external_labels, allow_pickle=False)):
        raise ValueError('External cluster labels differ from the checkpoint')
    n_clusters = int(clusters.max()) + 1
    if sorted(clusters.unique().tolist()) != list(range(n_clusters)):
        raise ValueError('Cluster labels are not contiguous')
    if tuple(state['protein_sem_emb'].shape) != (cfg.N_PROTEINS, cfg.SEMANTIC_DIM):
        raise ValueError('Protein semantic shape differs from saved configuration')
    if tuple(state['metabolite_sem_emb'].shape) != (cfg.N_METABOLITES, cfg.SEMANTIC_DIM):
        raise ValueError('Metabolite semantic shape differs from saved configuration')
    model = MultiModalPretrainModel(cfg, state['protein_sem_emb'],
                                   state['metabolite_sem_emb'], clusters, n_clusters)
    # Verify all keys even for the intentionally random neural-parameter control.
    random_state = None
    if init_mode == 'random':
        random_state = {k: v.clone() for k, v in model.state_dict().items()}
    elif init_mode != 'pretrained':
        raise ValueError(f'Unknown initialization {init_mode}')
    loaded = model.load_state_dict(state, strict=True)
    for c in range(n_clusters):
        expected = torch.where(clusters == c)[0]
        if not torch.equal(getattr(model, f'cidx_{c}'), expected):
            raise ValueError(f'Checkpoint cidx_{c} is inconsistent with cluster labels')
    if random_state is not None:
        model.load_state_dict(random_state, strict=True)
    report = dict(checkpoint=checkpoint.name, checkpoint_sha256=sha256_file(checkpoint),
                  config_sha256=sha256_file(pretrain_dir / 'config.json'),
                  strict_load=True, missing_keys=list(loaded.missing_keys),
                  unexpected_keys=list(loaded.unexpected_keys), init_mode=init_mode,
                  n_state_keys=len(state), n_clusters=n_clusters,
                  n_parameters=sum(p.numel() for p in model.parameters()),
                  config=cfg_dict)
    return model, report


class DownstreamAdapter(nn.Module):
    """Extract single-assay embeddings or concatenate the paired representations.

    Each half of the paired representation is zero when its assay is absent.
    """
    def __init__(self, model, modality='fused', frozen=True):
        super().__init__()
        if modality not in ('protein', 'metabolite', 'fused'):
            raise ValueError(modality)
        self.model, self.modality, self.frozen = model, modality, frozen
        self.output_dim = model.config.HIDDEN_DIM * (2 if modality == 'fused' else 1)
        # Tune the encoders and interaction layers used by the selected modality.
        for name, param in model.named_parameters():
            active = not any(x in name for x in ('recon_head', '_contrast', 'fuse_proj', 'cross_metabolite_head'))
            if modality == 'protein':
                active = active and (name.startswith('protein_') or name.startswith('modality_type_embed'))
            elif modality == 'metabolite':
                active = active and (name.startswith('metabolite_') or name.startswith('modality_type_embed'))
            param.requires_grad_(active and not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def _pooled(self, values, mask, modality):
        model, cfg = self.model, self.model.config
        mask = (mask > 0).to(values.dtype)
        values = torch.where(mask > 0, values, torch.zeros_like(values))
        if not torch.isfinite(values).all():
            raise ValueError(f'Nonfinite observed {modality} input')
        available = (mask.sum(-1) > 0).to(values.dtype)
        b = values.shape[0]
        if not bool(available.any()):
            return torch.zeros(b, cfg.HIDDEN_DIM, device=values.device, dtype=values.dtype), available
        if modality == 'protein':
            emb = model.protein_embed(values, mask, model.protein_sem_emb)
            emb = emb + model.modality_type_embed(torch.zeros(b, cfg.N_PROTEINS, device=values.device, dtype=torch.long))
            _, pooled = model.protein_encoder(emb, mask, model.cluster_labels,
                                              model._get_cidx_list(), available)
        else:
            emb = model.metabolite_embed(values, mask, model.metabolite_sem_emb)
            emb = emb + model.modality_type_embed(torch.ones(b, cfg.N_METABOLITES, device=values.device, dtype=torch.long))
            _, pooled = model.metabolite_encoder(emb, mask, available)
        return pooled, available

    def _enriched(self, protein, metabolite, has_protein, has_metabolite):
        """Apply cross-assay interaction and zero the embedding of each absent assay."""
        fusion = self.model.fusion
        both = has_protein * has_metabolite
        if fusion.training and fusion.modality_dropout > 0:
            both = both * (torch.rand(len(both), device=both.device) >= fusion.modality_dropout)
        mask = both[:, None, None]
        p, m = protein[:, None], metabolite[:, None]
        for i in range(fusion.n_layers):
            pc, _ = fusion.p2m_attn[i](p, m, m)
            p = fusion.p2m_norm[i](p + pc * mask)
            p = p + fusion.p2m_ffn[i](p) * mask
            mc, _ = fusion.m2p_attn[i](m, p, p)
            m = fusion.m2p_norm[i](m + mc * mask)
            m = m + fusion.m2p_ffn[i](m) * mask
        cross_p, cross_m = p[:, 0] - protein, m[:, 0] - metabolite
        pe = protein + fusion.protein_gate(cross_p) * cross_p * both[:, None]
        me = metabolite + fusion.metabolite_gate(cross_m) * cross_m * both[:, None]
        return pe * has_protein[:, None], me * has_metabolite[:, None]

    def forward(self, protein, protein_mask, metabolite, metabolite_mask):
        # Select the encoders needed for this input modality.
        if self.modality == 'protein':
            p, hp = self._pooled(protein, protein_mask, 'protein')
            return p * hp[:, None]
        if self.modality == 'metabolite':
            m, hm = self._pooled(metabolite, metabolite_mask, 'metabolite')
            return m * hm[:, None]
        p, hp = self._pooled(protein, protein_mask, 'protein')
        m, hm = self._pooled(metabolite, metabolite_mask, 'metabolite')
        pe, me = self._enriched(p, m, hp, hm)
        return torch.cat((pe, me), dim=-1)

    def extract_all(self, protein, protein_mask, metabolite, metabolite_mask):
        """Extract three input settings from one pair of encoder evaluations."""
        p, hp = self._pooled(protein, protein_mask, 'protein')
        m, hm = self._pooled(metabolite, metabolite_mask, 'metabolite')
        pe, me = self._enriched(p, m, hp, hm)
        return {'protein': p * hp[:, None], 'metabolite': m * hm[:, None],
                'fused': torch.cat((pe, me), dim=-1)}


class BinaryHead(nn.Module):
    def __init__(self, dim, hidden=128, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden),
                                    nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)
