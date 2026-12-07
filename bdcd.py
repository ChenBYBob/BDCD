"""BDCD - Bias-Compensated Cognitive Diagnosis with cross-signed virtual exercises.

Reference implementation of the model described in the paper.  One run has three stages:

  Phase 1 - warm-up
      Fit a tripartite encoder (students / exercises / concepts, with the correct and the
      incorrect interactions kept in two separate subgraphs) on the real interactions.

  Phase 2 - virtual-exercise generation (VEG)
      For every pair of exercises that share at least one concept, find the students
      who answered BOTH parents correctly and the students who answered BOTH wrongly, and
      create one shared virtual exercise per parent pair:
        * a POSITIVE edge to the disadvantaged students (both right),
        * a NEGATIVE edge to the advantaged students (both wrong).
      The virtual exercise inherits the interpolated concept profile
      Q_v = alpha * Q_a + (1 - alpha) * Q_b                                        Eq. (19)
      and is attached to the graph.  Two caps keep the synthetic signal from swamping the
      real one: a per-student dose cap rho (a student may virtualise at most `rho` times
      its own number of real edges of the same label) and a global cap
      `max_edge_ratio` (|E_virtual| <= max_edge_ratio * |E_real|).

  Phase 3 - fine-tuning
      Continue training on real + virtual interactions with
          L = L_BCE + beta * L_PDA + lambda * L_RCA
      where L_PDA aligns the predicted-score distributions of the SES groups
      (`framework.evaluation.multi_group_cs_loss`, 'global' strategy) and L_RCA pulls each
      group's embedding centroid towards the global centroid.

Usage
-----
    python bdcd.py --dataset pisa --epochs 101 --warmup_epochs 20 --lr 0.002 \
                   --aggr mean --seeds 800,801,802 --data_root ./data --out_dir ./results

Data, environment and the per-dataset settings used in the paper are described in
README.md and configs/BEST_PARAMS.md.
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree

from framework.evaluation import multi_group_cs_loss

# `<data_root>/<dataset>/` must contain response.csv, node_features.csv and q_matrix.csv.
DATASETS = ('pisa', 'assist', 'eedi', 'slp')




# --------------------------------------------------------------------------
# Tripartite encoder: separate correct / incorrect subgraphs
# --------------------------------------------------------------------------
class TriEncoderLast(MessagePassing):
    """`last` readout (x3 only). `self_conn=True` adds an INDEPENDENT self path.

    Motivation: `last` has no self term at all, so the fused single graph loses the
    only node-specific signal and collapses. Plain `mean` puts x0 back but adds it to
    BOTH branches, so (tp+tn) sees it with equal weight and the right/wrong
    differential is diluted. Routing x0 through its own transform keeps the
    self-information WITHOUT placing a shared term inside both branches -- which
    decouples the two effects that `last` and `mean` otherwise conflate.
    """

    def __init__(self, nu, ni, ns, dim, self_conn=False, third_channel=False,
                 fusion='sum'):
        super().__init__(aggr='add')
        self.total = nu + ni + ns
        self.offs = [nu, ni, ns]
        self.self_conn = self_conn
        self.third_channel = third_channel
        self.fusion = fusion
        self.emb = nn.Embedding(self.total, dim)
        nn.init.xavier_normal_(self.emb.weight)
        if fusion == 'concat':
            # ORCDF-style fusion: ONE Linear(k*d -> d) over the CONCATENATION of the
            # channels, instead of one transform per channel followed by addition.
            # A concat layer can mix channels per output dimension (output dim j reads
            # from some dims of the correct channel and some of the incorrect / virtual
            # ones), which a sum of separate transforms cannot express. ORCDF applies
            # this at every layer; here it fuses the final propagated representation of
            # each channel, which is the same operator at one place.
            self.fuse = nn.Linear((3 if third_channel else 2) * dim, dim)
        else:
            self.tp = nn.Linear(dim, dim)
            self.tn = nn.Linear(dim, dim)
            if third_channel:
                # Third additive channel fed ONLY by the virtual exercises. Giving it its
                # own transform lets the model decide how far to trust synthetic evidence,
                # which is impossible while virtual edges are folded into the correct /
                # incorrect channels.
                self.tv = nn.Linear(dim, dim)
                # Learnable trust gate, initialised to 1.0 (so the model starts at the
                # previous behaviour). If the synthetic channel carried useful signal the
                # optimiser would grow it; if the channel is redundant it is pushed towards
                # 0, which makes the value a direct readout of "is this channel used at all".
                self.vg = nn.Parameter(torch.tensor(1.0))
        if self_conn:
            self.ts = nn.Linear(dim, dim)
        # optional per-edge weights (None = unweighted adjacency)
        self.wp = self.wn = self.wv = None

    def set_weights(self, wp=None, wn=None, wv=None):
        self.wp, self.wn, self.wv = wp, wn, wv

    def forward(self, ep, en, x=None, ev=None):
        if x is None:
            x = self.emb.weight
        if self.fusion == 'concat':
            parts = [self._p(x, ep, self.wp), self._p(x, en, self.wn)]
            if self.third_channel:
                parts.append(self._p(x, ev, self.wv) if ev is not None else x)
            h = self.fuse(torch.cat(parts, dim=1))
        else:
            h = self.tp(self._p(x, ep, self.wp)) + self.tn(self._p(x, en, self.wn))
            if self.third_channel:
                h = h + self.vg * (self.tv(self._p(x, ev, self.wv))
                                   if ev is not None else self.tv(x))
        if self.self_conn:
            h = h + self.ts(x)
        return torch.split(h, self.offs)

    def _p(self, x, ei, w=None):
        if ei.size(1) == 0:
            return x
        r, c = ei
        if w is None:
            d = degree(r, self.total)
            n = (d[r] * d[c]).pow(-0.5)
        else:
            # weighted symmetric normalisation: d_i = sum_j w_ij, n_ij = w_ij / sqrt(d_i d_j)
            d = torch.zeros(self.total, device=x.device, dtype=w.dtype)
            d = d.index_add_(0, r, w)
            n = w * (d[r] * d[c]).clamp(min=1e-12).pow(-0.5)
        n[torch.isinf(n)] = 0.
        for _ in range(3):
            x = self.propagate(ei, x=x, norm=n)
        return x

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j


class TriEncoderMean(MessagePassing):
    def __init__(self, nu, ni, ns, dim, self_conn=False, third_channel=False,
                 fusion='sum'):
        super().__init__(aggr='add')
        self.total = nu + ni + ns
        self.offs = [nu, ni, ns]
        self.self_conn = self_conn
        self.third_channel = third_channel
        self.fusion = fusion
        self.emb = nn.Embedding(self.total, dim)
        nn.init.xavier_normal_(self.emb.weight)
        if fusion == 'concat':
            # ORCDF-style fusion: ONE Linear(k*d -> d) over the CONCATENATION of the
            # channels, instead of one transform per channel followed by addition.
            # A concat layer can mix channels per output dimension (output dim j reads
            # from some dims of the correct channel and some of the incorrect / virtual
            # ones), which a sum of separate transforms cannot express. ORCDF applies
            # this at every layer; here it fuses the final propagated representation of
            # each channel, which is the same operator at one place.
            self.fuse = nn.Linear((3 if third_channel else 2) * dim, dim)
        else:
            self.tp = nn.Linear(dim, dim)
            self.tn = nn.Linear(dim, dim)
            if third_channel:
                # Third additive channel fed ONLY by the virtual exercises. Giving it its
                # own transform lets the model decide how far to trust synthetic evidence,
                # which is impossible while virtual edges are folded into the correct /
                # incorrect channels.
                self.tv = nn.Linear(dim, dim)
                # Learnable trust gate, initialised to 1.0 (so the model starts at the
                # previous behaviour). If the synthetic channel carried useful signal the
                # optimiser would grow it; if the channel is redundant it is pushed towards
                # 0, which makes the value a direct readout of "is this channel used at all".
                self.vg = nn.Parameter(torch.tensor(1.0))
        if self_conn:
            self.ts = nn.Linear(dim, dim)
        # optional per-edge weights (None = unweighted adjacency)
        self.wp = self.wn = self.wv = None

    def set_weights(self, wp=None, wn=None, wv=None):
        self.wp, self.wn, self.wv = wp, wn, wv

    def forward(self, ep, en, x=None, ev=None):
        if x is None:
            x = self.emb.weight
        if self.fusion == 'concat':
            parts = [self._p(x, ep, self.wp), self._p(x, en, self.wn)]
            if self.third_channel:
                parts.append(self._p(x, ev, self.wv) if ev is not None else x)
            h = self.fuse(torch.cat(parts, dim=1))
        else:
            h = self.tp(self._p(x, ep, self.wp)) + self.tn(self._p(x, en, self.wn))
            if self.third_channel:
                h = h + self.vg * (self.tv(self._p(x, ev, self.wv))
                                   if ev is not None else self.tv(x))
        if self.self_conn:
            h = h + self.ts(x)
        return torch.split(h, self.offs)

    def _p(self, x, ei, w=None):
        if ei.size(1) == 0:
            return x
        r, c = ei
        if w is None:
            d = degree(r, self.total)
            n = (d[r] * d[c]).pow(-0.5)
        else:
            d = torch.zeros(self.total, device=x.device, dtype=w.dtype)
            d = d.index_add_(0, r, w)
            n = w * (d[r] * d[c]).clamp(min=1e-12).pow(-0.5)
        n[torch.isinf(n)] = 0.
        embs = [x]
        for _ in range(3):
            x = self.propagate(ei, x=x, norm=n)
            embs.append(x)
        return torch.mean(torch.stack(embs, dim=0), dim=0)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j
























class UnifiedCDModel(nn.Module):
    """Tripartite encoder plus the paper's interaction layer.

    The encoder keeps the correct and the incorrect interactions in two subgraphs that
    share the concept nodes, so "what the student got right" and "what the student got
    wrong" are propagated separately and combined only at the interaction layer.
    `aggr` selects the read-out: 'last' (final layer only) or 'mean' (mean over layers).
    """

    def __init__(self, nu, ni, ns, dim, aggr='mean'):
        super().__init__()
        self.ns = ns
        self_conn = aggr.endswith('_self')
        base = aggr[:-5] if self_conn else aggr
        self.enc = (TriEncoderMean(nu, ni, ns, dim, self_conn=self_conn)
                    if base == 'mean'
                    else TriEncoderLast(nu, ni, ns, dim, self_conn=self_conn))
        self.sf = nn.Linear(dim, 1)          # mastery  w.r.t. each concept
        self.df = nn.Linear(dim, 1)          # difficulty w.r.t. each concept
        self.de = nn.Embedding(ni, 1)        # exercise easiness prior
        self.mlp = nn.Sequential(nn.Linear(ns, 256), nn.Tanh(),
                                 nn.Linear(256, 1), nn.Sigmoid())

    def _enc(self, up, un):
        return self.enc(up, un)

    def set_weights(self, wp=None, wn=None):
        """Attach per-edge weights for the knowledge edges (optional, see q_weighted)."""
        self.enc.set_weights(wp, wn)

    def forward(self, up, un, u, i, q):
        """p(correct) for the (student, exercise) pairs `u` / `i`.

        `q` is the exercise's concept profile; the concept-wise mastery/difficulty
        difference is weighted by it, so a response only depends on the concepts it
        actually involves.
        """
        ug, ig, sg = self._enc(up, un)
        sv, iv = ug[u], ig[i]
        kv = sg.unsqueeze(0).repeat(u.size(0), 1, 1)
        m = torch.sigmoid(self.sf(sv.unsqueeze(1).repeat(1, self.ns, 1) * kv)).squeeze(-1)
        d = torch.sigmoid(self.df(iv.unsqueeze(1).repeat(1, self.ns, 1) * kv)).squeeze(-1)
        return self.mlp(torch.sigmoid(self.de(i)) * (m - d) * q).squeeze(-1)

    def get_item_emb(self, up, un):
        # generation-time only -> no gradient needed
        with torch.no_grad():
            return self._enc(up, un)[1]

    def get_student_emb(self, up, un, u_ids):
        # MUST keep the autograd graph: the RCA term is differentiated through this.
        ug, _, _ = self._enc(up, un)
        return ug[u_ids]


def build_tri_graph(ut, it, tl, q_matrix, nu, ni_total, device, with_weights=False):
    """Build (correct, incorrect) tripartite edge lists.

    with_weights=True additionally returns a per-edge float weight for BOTH lists, whose
    entries are 1.0 for interaction edges and Q_ij for knowledge edges. This is what lets
    a virtual exercise with a fractional Q_v (Eq. 20 averages two multi-label rows) attach
    to each of its concepts with that weight instead of an unweighted edge.
    """
    oi, os_ = nu, nu + ni_total
    qm = q_matrix.to(device)
    qe = torch.nonzero(qm)
    ie = torch.stack([qe[:, 0] + oi, qe[:, 1] + os_], dim=0)
    ie = torch.cat([ie, ie.flip(0)], dim=1)
    iw = qm[qe[:, 0], qe[:, 1]]
    iw = torch.cat([iw, iw])
    pm, nm = (tl == 1), (tl == 0)
    up = (torch.stack([ut[pm], it[pm] + oi], dim=0) if pm.sum() > 0
          else torch.empty((2, 0), dtype=torch.long, device=device))
    if up.numel() > 0:
        up = torch.cat([up, up.flip(0)], dim=1)
    un = (torch.stack([ut[nm], it[nm] + oi], dim=0) if nm.sum() > 0
          else torch.empty((2, 0), dtype=torch.long, device=device))
    if un.numel() > 0:
        un = torch.cat([un, un.flip(0)], dim=1)
    gp, gn = torch.cat([up, ie], dim=1), torch.cat([un, ie], dim=1)
    if not with_weights:
        return gp, gn
    ones_p = torch.ones(up.size(1), dtype=torch.float32, device=device)
    ones_n = torch.ones(un.size(1), dtype=torch.float32, device=device)
    return gp, gn, torch.cat([ones_p, iw]), torch.cat([ones_n, iw])


def ses_ortho_loss(student_emb, school_ids, num_groups):
    """RCA: pull each group's embedding centroid towards the global centroid.
    Groups with fewer than 5 students are skipped."""
    if len(school_ids) < 10:
        return torch.tensor(0.0, device=student_emb.device)
    global_mean = student_emb.mean(dim=0)
    loss, count = 0.0, 0
    for g in range(num_groups):
        mask = (school_ids == g)
        if mask.sum() >= 5:
            loss = loss + ((student_emb[mask].mean(dim=0) - global_mean) ** 2).sum()
            count += 1
    return loss / max(count, 1)


def _rbf_mean(a, b, sigma):
    return torch.exp(-torch.cdist(a, b).pow(2) / (2.0 * sigma ** 2)).mean()


def _cap(x, n=1024):
    """Randomly cap the number of vectors so kernel cost is bounded for any batch size."""
    if x.size(0) <= n:
        return x
    idx = torch.randperm(x.size(0), device=x.device)[:n]
    return x[idx]


def cs_divergence_vectors(p, q, sigma=None, cap=1024):
    """Cauchy-Schwarz divergence between two SETS OF VECTORS.

    NOTE: framework.evaluation.cs_divergence_loss is scalar-only -- it does
    `preds.view(-1, 1)`, so feeding it an (n, d) embedding matrix flattens it to
    (n*d, 1) and builds an (n*d)^2 kernel (that is what OOM'd at 16 GiB). This
    version keeps the vector structure and uses an RBF kernel over vectors, with
    sigma chosen by the median heuristic.
    """
    if p.numel() == 0 or q.numel() == 0:
        return torch.tensor(0.0, device=p.device)
    p, q = _cap(p, cap), _cap(q, cap)
    if sigma is None:
        with torch.no_grad():
            sub = _cap(q, 512)
            d = torch.cdist(sub, sub)
            nz = d[d > 0]
            sigma = (nz.median() if nz.numel() else torch.tensor(1.0, device=q.device))
            sigma = sigma.clamp(min=1e-6)
    kpp = _rbf_mean(p, p, sigma)
    kqq = _rbf_mean(q, q, sigma)
    kpq = _rbf_mean(p, q, sigma)
    return torch.log(kpp + 1e-8) + torch.log(kqq + 1e-8) - 2.0 * torch.log(kpq + 1e-8)


def ses_cs_loss(student_emb, school_ids, num_groups, sigma=None):
    """DISTRIBUTIONAL version of RCA.

    `ses_ortho_loss` matches only the FIRST MOMENT: it pulls each group's centroid to
    the global centroid. Two groups whose masteries share a mean but differ in spread
    or shape count as aligned, yet they still yield different predictions. This instead
    minimises a Cauchy-Schwarz divergence (the same family PDA uses) between each
    group's mastery distribution and the global one -- centroid matching is the
    infinite-bandwidth special case.
    """
    if len(school_ids) < 10:
        return torch.tensor(0.0, device=student_emb.device)
    total, count = 0.0, 0
    for g in range(num_groups):
        mask = (school_ids == g)
        if mask.sum() >= 5:
            total = total + cs_divergence_vectors(student_emb[mask], student_emb, sigma)
            count += 1
    return total / max(count, 1)


# ==========================================================================
#  Virtual exercise generation (VEG)
# ==========================================================================
def transfer_warmup_weights(old, new, mode, nu, ni_orig, ni_total, ns):
    """Copy the warm-up model's weights into the Phase-3 model (in place).

    mode
      'all'      : embedding tables + difficulty table + prediction heads (sf/df/mlp)
      'emb_only' : the two representation tables only; the heads start from scratch
      'none'     : everything from scratch (the warm-up still runs, because Eq. (19)
                   needs the parents' rows)

    The embedding table is laid out as [students nu | exercises ni | concepts ns], and
    ni grows from ni_orig to ni_total because the virtual exercises are appended to the
    item block.
    The copy therefore has to be done BLOCK-WISE: a naive prefix copy of length
    nu+ni_orig+ns would write the old concept block into the new virtual-item block and
    leave the concept block at its random initialisation.
    A prefix copy would silently produce exactly that corruption, so each block is
    copied on its own index range.
    """
    def _is_head(k):
        return k.startswith('sf.') or k.startswith('df.') or k.startswith('mlp.')

    if mode == 'none':
        return
    with torch.no_grad():
        for k in new:
            if mode == 'emb_only' and _is_head(k):
                continue
            if k == 'enc.emb.weight':
                new[k][:nu].copy_(old[k][:nu])                              # students
                new[k][nu:nu + ni_orig].copy_(old[k][nu:nu + ni_orig])      # real exercises
                if ns:
                    new[k][nu + ni_total:nu + ni_total + ns].copy_(
                        old[k][nu + ni_orig:nu + ni_orig + ns])             # concepts
                continue
            if k == 'de.weight':
                n = min(old[k].size(0), ni_orig)
                new[k][:n].copy_(old[k][:n])                                # real exercises only
                continue
            if k in old and old[k].shape == new[k].shape:
                new[k].copy_(old[k])
            elif k in old and k == 'enc.fuse.weight' and new[k].shape[0] == old[k].shape[0]:
                new[k][:, :old[k].size(1)].copy_(old[k])
            elif (k in old and old[k].dim() == new[k].dim() > 0
                  and old[k].shape[1:] == new[k].shape[1:]):
                n = min(old[k].size(0), new[k].size(0))
                new[k][:n].copy_(old[k][:n])


def build_candidate_pools(train_df, q_matrix, item_emb, user_ses, ga, gm,
                          pairing='concept', candidate='perf', user_gap=None):
    """Candidate pools P_pos / P_neg exactly as in the paper, with switches.

    candidate:
      'perf'   : paper Eq. (16)/(17) -- pool chosen by GROUP mean accuracy.
      'random' : pool assigned by coin flip.
      'gap'    : FAIRNESS-GATED. Pool chosen by the student's own measured
                 under-prediction gap, i.e. how far below the cohort's mean
                 TPR-proxy their current model prediction sits. Students the model
                 under-predicts contribute positive (success) pairs; students it
                 over-predicts contribute negative pairs. This targets the exact
                 quantity EO measures, and uses NO protected attribute at all.
    """
    qm = q_matrix.cpu().numpy()
    # Two exercises may be paired when they SHARE AT LEAST ONE concept, i.e. when their
    # q-rows intersect (the multi-label rows of ASSIST and SLP make this strictly more
    # permissive than "the same primary concept").
    qb = qm > 0

    if candidate == 'perf':
        def use_positive(u):                    # disadvantaged -> wants CORRECT pairs
            ses = user_ses.get(u, 0)
            return ga.get(ses, gm) < gm
    elif candidate == 'gap':
        def use_positive(u):
            return user_gap.get(u, 0.0) > 0.0
    else:                                       # 'random': pool assignment is random
        rng = np.random.RandomState(0)
        coin = {u: bool(rng.rand() < 0.5) for u in user_ses}

        def use_positive(u):
            return coin.get(u, True)

    pu, nu_ = defaultdict(set), defaultdict(set)
    for u_val, group in train_df.groupby('user_id'):
        pos_side = use_positive(u_val)
        items = group[group['score'] == (1 if pos_side else 0)]['item_id'].values
        target = pu if pos_side else nu_
        n = len(items)
        if pairing == 'concept':
            for x in range(n):
                for y in range(x + 1, n):
                    ia, ib = int(items[x]), int(items[y])
                    if (qb[ia] & qb[ib]).any():
                        target[(min(ia, ib), max(ia, ib))].add(u_val)
        else:                                   # 'random' pairing, no concept check
            for x in range(n):
                for y in range(x + 1, n):
                    ia, ib = int(items[x]), int(items[y])
                    target[(min(ia, ib), max(ia, ib))].add(u_val)
    return pu, nu_


def generate_virtual(train_df, q_matrix, ni_orig, item_emb, user_ses, ga, gm,
                     max_edge_ratio=0.2, mode='both', pairing='concept',
                     candidate='perf', ranking='cooc', ranking_type='cooc',
                     share=0.5, seed=0, alloc='edge', deg_cap=0,
                     virtual_nodes='pair', user_gap=None, pair_rule='separate',
                     ses_min=None, user_ses_raw=None,
                     virt_cap_frac=None, virt_cap_frac_neg=None, pool_frac=None,
                     virtual_repeat=1, neg_fill=0.0):
    """Virtual-exercise generator.

    Returns (expanded_q, pos_edges, neg_edges, n_pos, n_neg, ni_total, n_edges,
    parents).

    pair_rule:
      'separate' : positive and negative pairs come from disjoint
                   pool entries and every virtual exercise carries ONE label.
      'shared'   : CROSS-SIGNED. A virtual exercise built from parents (j1, j2) is kept
                   only if BOTH pools contain that pair, i.e. some disadvantaged student
                   answered both parents correctly AND some advantaged student answered
                   both parents incorrectly. That single virtual exercise then receives a
                   positive edge (label 1) to the first group and a negative edge (label
                   0) to the second. The item-side representation is shared, so the model
                   cannot explain the two outcomes through the item and must separate the
                   two students through their mastery vectors -- which is exactly the
                   quantity the fairness terms act on.
    """
    qm = q_matrix.cpu().numpy()
    ns = qm.shape[1]
    n_orig = len(train_df)
    max_edges = int(max_edge_ratio * n_orig)

    pu, nu_ = build_candidate_pools(train_df, q_matrix, item_emb, user_ses, ga, gm,
                                    pairing, candidate, user_gap)
    if mode == 'pos':
        nu_ = defaultdict(set)
    elif mode == 'neg':
        pu = defaultdict(set)

    item_emb_np = item_emb.detach().cpu().numpy()
    norm = item_emb_np / (np.linalg.norm(item_emb_np, axis=1, keepdims=True) + 1e-8)
    sim = norm @ norm.T

    rng = np.random.RandomState(seed)

    def order(pool, rtype):
        if rtype == 'cooc':
            return sorted(pool.items(), key=lambda x: -len(x[1]))
        if rtype == 'sim':                      # by item-embedding similarity
            return sorted(pool.items(), key=lambda x: -sim[x[0][0], x[0][1]])
        items = list(pool.items())
        rng.shuffle(items)                      # 'random'
        return items

    sp = order(pu, ranking_type if ranking == 'cooc' else 'random')
    sn = order(nu_, ranking_type if ranking == 'cooc' else 'random')

    def cut_pool(pairs):
        """Candidate-pool-size knob.

        Keeps only the top `pool_frac` of the RANKED candidate list. The edge budget is
        fixed by `max_edge_ratio`, so a smaller pool spends the same budget on fewer,
        higher-degree virtual exercises; pool_frac >= 1.0 means "use every candidate
        pair".
        """
        if pool_frac is None or pool_frac >= 1.0:
            return pairs
        k = max(1, int(round(pool_frac * len(pairs))))
        return pairs[:k]

    sp, sn = cut_pool(sp), cut_pool(sn)

    if mode == 'pos':
        sn = []
    elif mode == 'neg':
        sp = []

    def greedy_prefix(pairs, cap_edges, cap_nodes, cap_users=0):
        """Greedily take pairs (already ranked) until either cap is reached.

        cap_users > 0 truncates each virtual exercise to at most that many students.
        Without such a cap, ranking by co-occurrence makes the edge budget buy a FEW
        very high-degree pairs, and a virtual exercise shared by many same-group
        students acts as an intra-group hub: it sends the same message to all of them
        (homogenising the group towards its own centroid) while inflating each member's
        degree, which dilutes their real evidence through the 1/sqrt(d_i d_j)
        normalisation. Capping the degree spreads the same budget over many low-degree
        virtual exercises instead.
        Returns (selected_pairs, used_edges, used_nodes)."""
        sel, used_e = [], 0
        for pr, us in pairs:
            if len(sel) >= cap_nodes:
                break
            if cap_users and len(us) > cap_users:
                us = set(sorted(us)[:cap_users])
            if used_e + len(us) > cap_edges:
                break
            sel.append((pr, us))
            used_e += len(us)
        return sel, used_e, len(sel)

    pos_pairs, neg_pairs = [], []
    used_p = used_n = 0

    if pair_rule == 'shared':
        # ---------------- CROSS-SIGNED pairs (one node, both labels) ----------
        if mode != 'both':
            raise ValueError("pair_rule='shared' requires mode='both'")
        keys = set(pu) & set(nu_)
        # rank by the TOTAL co-occurrence of the pair on both sides, so a pair is
        # preferred when many students on either side can use it
        joint = {k: pu[k] | nu_[k] for k in keys}
        order_shared = order(joint, ranking_type if ranking == 'cooc' else 'random')
        order_shared = cut_pool(order_shared)
        # PER-STUDENT DOSE CAP. Without it a student's synthetic neighbourhood can
        # dominate its real one: most of what the 1/sqrt(d_i d_j) normaliser then sees
        # is fabricated, its real evidence is diluted, and its predicted positive rate
        # collapses. `virt_cap_frac` caps a student's fabricated edges to that FRACTION
        # OF ITS OWN REAL EDGES ON THE SAME SIDE, so the real:synthetic ratio stays
        # bounded by construction and cannot be driven by group size.
        dpos = train_df[train_df['score'] == 1].groupby('user_id').size().to_dict()
        dneg = train_df[train_df['score'] == 0].groupby('user_id').size().to_dict()
        if virt_cap_frac is None:
            budget_p = budget_n = None
        else:
            budget_p = {u: int(virt_cap_frac * dpos.get(u, 0)) for u in user_ses}
            fn = virt_cap_frac if virt_cap_frac_neg is None else virt_cap_frac_neg
            budget_n = {u: int(fn * dneg.get(u, 0)) for u in user_ses}
        for (i1, i2), _ in order_shared:
            up, un = sorted(pu[(i1, i2)]), sorted(nu_[(i1, i2)])
            if ses_min is not None:
                # Drop students whose RAW `ses_level` is below `ses_min` from the
                # candidate pools (e.g. to keep the "unknown SES" stratum, coded -1, out
                # of them).  NOTE: `ses_min` is in raw ses_level space while `user_ses` is
                # the canonical group id, so the comparison uses `user_ses_raw`.
                _raw = user_ses_raw if user_ses_raw is not None else user_ses
                up = [u for u in up if _raw.get(u, -1) >= ses_min]
                un = [u for u in un if _raw.get(u, -1) >= ses_min]
            if budget_p is not None:
                up = [u for u in up if budget_p.get(u, 0) > 0]
                un = [u for u in un if budget_n.get(u, 0) > 0]
            if deg_cap:
                up, un = up[:deg_cap], un[:deg_cap]
            if not (up and un):
                continue
            if used_p + used_n + len(up) + len(un) > max_edges:
                break
            pos_pairs.append(((i1, i2), up))
            neg_pairs.append(((i1, i2), un))
            used_p += len(up)
            used_n += len(un)
            if budget_p is not None:
                for u in up:
                    budget_p[u] -= 1
                for u in un:
                    budget_n[u] -= 1
    elif alloc == 'edge':
        # ---- meter the budget in EDGES (paper Eq. 23) -------------------------
        cap_p = int(max_edges * share) if mode == 'both' else max_edges
        cap_n = (max_edges - cap_p) if mode == 'both' else max_edges
        # The caps are final, and the leftover pass is bounded by the true remaining
        # room, so the total number of virtual edges can never exceed `max_edges`.
        pos_pairs, used_p, _ = greedy_prefix(sp, cap_p, 10 ** 9, deg_cap)
        neg_pairs, used_n, _ = greedy_prefix(sn, cap_n, 10 ** 9, deg_cap)
        room = max(0, max_edges - used_p - used_n)
        extra_n, e_n, _ = greedy_prefix(sn[len(neg_pairs):], room, 10 ** 9, deg_cap)
        neg_pairs += extra_n; used_n += e_n
        room = max(0, max_edges - used_p - used_n)
        extra_p, e_p, _ = greedy_prefix(sp[len(pos_pairs):], room, 10 ** 9, deg_cap)
        pos_pairs += extra_p; used_p += e_p

    else:
        # ---- meter the budget in NODES (each virtual exercise costs 1) --------
        # Target node counts depend on the allocation policy:
        #   node_balance : equal number of virtual exercises from each pool
        #   node_pool    : proportional to the candidate-pool sizes
        if mode == 'both':
            if alloc == 'node_pool':
                tot = max(len(sp) + len(sn), 1)
                rp, rn = len(sp) / tot, len(sn) / tot
            else:                                   # node_balance
                rp = rn = 0.5
        else:
            rp, rn = (1.0, 0.0) if mode == 'pos' else (0.0, 1.0)

        # provisional selection at a generous node cap to learn the edge cost/node
        prov_p, _, _ = greedy_prefix(sp, 10 ** 12, 10 ** 9)
        prov_n, _, _ = greedy_prefix(sn, 10 ** 12, 10 ** 9)

        def cost_for(target, prov):
            """edges needed to take `target` nodes from the greedy prefix"""
            t = int(target)
            return sum(len(us) for _, us in prov[:t]), len(prov)

        # binary-search a common scale s so that cost_p(s)+cost_n(s) <= max_edges
        lo, hi = 0.0, 1.0
        best = (0, 0)
        for _ in range(40):
            mid = (lo + hi) / 2
            tp, _ = cost_for(rp * mid * (len(sp) + len(sn)), prov_p)
            tn, _ = cost_for(rn * mid * (len(sp) + len(sn)), prov_n)
            if tp + tn <= max_edges:
                best = (rp * mid * (len(sp) + len(sn)),
                        rn * mid * (len(sp) + len(sn)))
                lo = mid
            else:
                hi = mid
        tgt_p, tgt_n = int(best[0]), int(best[1])
        if mode == 'pos':
            tgt_n = 0
        if mode == 'neg':
            tgt_p = 0
        pos_pairs, used_p, _ = greedy_prefix(sp, max_edges, tgt_p, deg_cap)
        neg_pairs, used_n, _ = greedy_prefix(sn, max_edges - used_p, tgt_n, deg_cap)

    # materialise virtual items. `parents[v - ni_orig] = (j_a, j_b)` records which two
    # real exercises each virtual exercise was built from -- needed for Eq. (19).
    #
    # virtual_nodes:
    #   'pair'    (default) ONE node per exercise pair, shared by every student who
    #             owns that pair. Measured consequence: the shared node becomes an
    #             intra-group HUB (e.g. 190 positive nodes with 50 same-group students
    #             each), so it sends one identical message to all of them and pulls the
    #             whole group toward its own centroid -- the opposite of the intended
    #             individual compensation.
    #   'student' ONE node per (student, pair), i.e. degree exactly 1. Each compensated
    #             student gets a PRIVATE virtual exercise, so compensation stays
    #             individual: no hub, no co-membership path between same-group
    #             students, and the model cannot read group membership off the
    #             augmented structure. This is what makes VEG usable as a FAIRNESS
    #             mechanism rather than only an accuracy one.
    per_student = (virtual_nodes == 'student')
    vid = ni_orig
    pe, ne, qvecs, parents = [], [], [], []
    rep = max(1, int(virtual_repeat))
    if pair_rule == 'shared':
        # ONE node per cross-signed pair: the same virtual exercise id is used for the
        # positive edge set and the negative edge set.
        #
        # `virtual_repeat = k > 1` re-synthesises the same parent pair as k separate
        # virtual exercises and splits its students across them round-robin, which keeps
        # the EDGE count while cutting each node's degree by k (duplicating a node instead
        # would only up-weight its edges).  A slice is dropped if either side comes out
        # empty, since it would no longer be cross-signed.  The shipped setting is k = 1.
        for (p_pos, p_neg) in zip(pos_pairs, neg_pairs):
            (i1, i2), up = p_pos
            _, un = p_neg
            qv = ((qm[i1] + qm[i2]) / 2.0).astype(np.float32)
            # optional NEGATIVE TOP-UP (`neg_fill`).  A cross-signed pair typically has far
            # fewer negative than positive students (SLP: 34 vs 252), so the fabricated dose
            # is 88:12 even though the per-side budgets would allow 70:30.  When `neg_fill`
            # is set, the SAME negative edges are repeated until the node's negative share
            # reaches that target -- repeated (u, vid) pairs coalesce-ADD in the adjacency
            # (`build_tri_graph` returns a raw edge list and the sparse tensor sums
            # duplicates), so this raises both the negative message weight and the student's
            # degree.  The degree side is the dilution risk documented for ASSIST, which is
            # why the repetition is capped at 8x.
            rep_neg = 1
            if neg_fill and 0.0 < neg_fill < 1.0 and un:
                want = len(up) * neg_fill / (1.0 - neg_fill)
                rep_neg = int(min(8, max(1, -(-int(round(want)) // len(un)))))
            if rep == 1:
                for u in up:
                    pe.append((u, vid))
                for _ in range(rep_neg):
                    for u in un:
                        ne.append((u, vid))
                qvecs.append(qv)
                parents.append((int(i1), int(i2)))
                vid += 1
                continue
            ups = [sorted(up)[j::rep] for j in range(rep)]
            uns = [sorted(un)[j::rep] for j in range(rep)]
            for j in range(rep):
                if not (ups[j] and uns[j]):
                    continue                     # would break the cross-signed property
                for u in ups[j]:
                    pe.append((u, vid))
                for _ in range(rep_neg):
                    for u in uns[j]:
                        ne.append((u, vid))
                qvecs.append(qv)
                parents.append((int(i1), int(i2)))
                vid += 1
    else:
        for pairs, out in ((pos_pairs, pe), (neg_pairs, ne)):
            for (i1, i2), users in pairs:
                qv = ((qm[i1] + qm[i2]) / 2.0).astype(np.float32)
                if per_student:
                    for u in users:
                        out.append((u, vid))
                        qvecs.append(qv)
                        parents.append((int(i1), int(i2)))
                        vid += 1
                else:
                    for u in users:
                        out.append((u, vid))
                    qvecs.append(qv)
                    parents.append((int(i1), int(i2)))
                    vid += 1
    nv = vid - ni_orig
    if nv:
        vq = np.zeros((nv, ns), dtype=np.float32)
        for k in range(min(nv, len(qvecs))):
            vq[k] = qvecs[k]
        eq = torch.tensor(np.vstack([qm, vq]), dtype=torch.float32)
    else:
        eq = q_matrix
    # len(pe)+len(ne), not the pair sums: with `neg_fill` the same negative edge can be
    # repeated, and the reported dose must reflect what was actually built
    n_edges = len(pe) + len(ne)
    return (eq, pe, ne, len(pos_pairs), len(neg_pairs), ni_orig + nv, n_edges,
            parents)


# ==========================================================================
#  Metrics
# ==========================================================================
def _ece(y, p, n_bins=10):
    """Expected Calibration Error with equal-width bins.  y in {0,1}, p in (0,1)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def _group_block(prefix, sl, sp, probs_g):
    """Per-group metrics: count, AUC, ACC, TPR, FPR, TNR, PPV (precision), PPR (predicted
    positive rate), Brier and ECE.  Small groups are scored too (their size is kept)."""
    out = {'count': int(len(sl))}
    pos_m, neg_m = (sl == 1), (sl == 0)
    tnr = accuracy_score(sl[neg_m], sp[neg_m]) if neg_m.sum() else 0.0
    out['AUC'] = float(roc_auc_score(sl, probs_g)) if (pos_m.sum() and neg_m.sum()) else float('nan')
    out['ACC'] = float(accuracy_score(sl, sp))
    out['TPR'] = float(accuracy_score(sl[pos_m], sp[pos_m])) if pos_m.sum() else 0.0
    out['FPR'] = float(1 - tnr) if neg_m.sum() else 0.0
    out['TNR'] = float(tnr)
    tp = int(((sp == 1) & (sl == 1)).sum())
    fp = int(((sp == 1) & (sl == 0)).sum())
    out['PPV'] = float(tp / (tp + fp)) if (tp + fp) else float('nan')   # precision
    out['PPR'] = float(sp.mean())                                       # predicted pos. rate
    out['Brier'] = float(np.mean((probs_g - sl) ** 2))
    out['ECE'] = _ece(sl.astype(float), probs_g.astype(float))
    return out


def compute_metrics(test_df, probs, binarize=False, thr=0.5):
    """binarize=True for datasets with graded responses (SLP uses partial credit:
    56 distinct score values, and sklearn rejects them as a binary target).
    ACC/F1/TPR/FPR then use score >= thr as the positive class; RMSE keeps the raw score.

    Each group also gets AUC / ACC / TPR / FPR / TNR / PPV / PPR / Brier / ECE, and the
    row carries the worst group and the across-group AUC spread on top of the aggregate
    metrics above.

    """
    raw = test_df['score'].values.astype(float)
    labels = (raw >= thr).astype(int) if binarize else raw
    preds = (probs > thr).astype(int)
    r = {'AUC': roc_auc_score(labels, probs), 'ACC': accuracy_score(labels, preds),
         'F1': f1_score(labels, preds, zero_division=0),
         'RMSE': float(np.sqrt(mean_squared_error(raw, probs))),
         'Brier': float(np.mean((probs - labels) ** 2)),
         'ECE': _ece(labels.astype(float), probs.astype(float))}
    tprs, fprs, srs = [], [], []
    g_auc, g_acc, g_min_n = [], [], []
    # `ses_level` is now the CANONICAL group id (sorted enumeration, `-1` gets its own id);
    # `ses_raw` keeps the original value so the column names stay SES_0../SES_Unknown.
    has_raw = 'ses_raw' in test_df.columns
    g_names = {}
    for g in sorted(test_df['ses_level'].unique()):
        m = (test_df['ses_level'] == g).values
        sl, sp, pr = labels[m], preds[m], probs[m]
        raw = int(test_df.loc[m, 'ses_raw'].iloc[0]) if (has_raw and m.any()) else int(g)
        name = 'SES_Unknown' if raw == -1 else f'SES_{raw}'
        g_names[g] = name
        blk = _group_block(name, sl, sp, pr)
        for k, v in blk.items():
            r[f'{name}_{k}'] = v
        # legacy column name (SR = PPR)
        r[f'{name}_SR'] = blk['PPR']
        tprs.append(blk['TPR']); fprs.append(blk['FPR']); srs.append(blk['PPR'])
        g_auc.append(blk['AUC']); g_acc.append(blk['ACC']); g_min_n.append(blk['count'])
    r['EO'] = max(tprs) - min(tprs)
    # Some code bases call the TPR gap EOD and others call max(TPR gap, FPR gap) EOD;
    # all three are reported so the numbers can be compared under either convention.
    r['TPR_gap'] = r['EO']
    r['FPR_gap'] = max(fprs) - min(fprs)
    r['EOD_legacy'] = r['TPR_gap']
    r['EOD'] = max(r['TPR_gap'], r['FPR_gap'])
    r['AOD'] = (r['EO'] + max(fprs) - min(fprs)) / 2.0
    r['SP'] = max(srs) - min(srs)
    # ---- group-level summary ----
    valid_auc = [a for a in g_auc if not (isinstance(a, float) and np.isnan(a))]
    r['worst_group_TPR'] = min(tprs)
    r['worst_group_ACC'] = min(g_acc)
    r['worst_group_AUC'] = min(valid_auc) if valid_auc else float('nan')
    r['AUC_gap'] = (max(valid_auc) - min(valid_auc)) if valid_auc else float('nan')
    r['min_group_size'] = min(g_min_n)
    r['max_group_ECE'] = max(r[f'{g_names[g]}_ECE']
                             for g in sorted(test_df['ses_level'].unique()))
    return r


# ==========================================================================
#  Training
# ==========================================================================
def run_one(dataset, data_dir, seed, cfg, gpu=0, warmup_epochs=20, epochs=101,
            lr=0.002, aggr=None, max_edge_ratio=0.2, verbose=True, tag='',
            save_probs=None):
    """Train and evaluate one BDCD run (Phases 1-3) and return its metric row."""
    device = torch.device(f'cuda:{gpu}')
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Two knobs kept for the LightGCN-baseline comparison:
    #   dim          : embedding size (LightGCN-CDM uses 64; we default to 32)
    #   no_knowledge : True drops the exercise-concept edges, i.e. degenerates into the
    #                  student-exercise bipartite graph of the original LightGCN
    dim = int(cfg.get('dim', 32))
    no_knowledge = bool(cfg.get('no_knowledge', False))

    def graph(ut_, it_, tl_, qm_, ni_tot_):
        if no_knowledge:
            qm_ = torch.zeros_like(qm_)
        return build_tri_graph(ut_, it_, tl_, qm_, nu, ni_tot_, device)

    d = data_dir
    resp = pd.read_csv(f'{d}/response.csv')
    nodes = pd.read_csv(f'{d}/node_features.csv')
    q_df = pd.read_csv(f'{d}/q_matrix.csv')
    resp = resp.merge(nodes[['user_id', 'ses_level']], on='user_id')

    nu = int(nodes['user_id'].nunique())
    ni_orig = int(len(q_df))
    ns = q_df.shape[1] - 1
    q_matrix = torch.tensor(q_df.drop(columns=['item_id']).values, dtype=torch.float32)
    # ---- SES groups ------------------------------------------------------------------
    # `ses_level` is not necessarily contiguous (ASSIST has {-1,1,2,3,4}, SLP {-1,0..5})
    # while the group losses loop over `range(num_groups)`, so the raw values are mapped
    # to dense ids by sorted enumeration (`-1` = "unknown SES" keeps its own id).  The
    # original value is preserved in `ses_raw` for the column names (SES_0.., SES_Unknown).
    ses_values = sorted(int(v) for v in pd.unique(nodes['ses_level']))
    ses_to_idx = {v: i for i, v in enumerate(ses_values)}
    ses_raw_of_idx = {i: v for v, i in ses_to_idx.items()}
    num_ses = len(ses_values)
    resp['ses_raw'] = resp['ses_level'].astype(int)
    resp['ses_level'] = resp['ses_level'].map(ses_to_idx).astype(int)
    train_df, test_df = train_test_split(resp, test_size=0.2, random_state=seed)
    if aggr is None:
        aggr = 'last' if dataset == 'pisa' else 'mean'

    ut = torch.tensor(train_df['user_id'].values, device=device)
    it = torch.tensor(train_df['item_id'].values, device=device)
    tl = torch.tensor(train_df['score'].values, dtype=torch.float32, device=device)
    school = torch.tensor(train_df['ses_level'].values, dtype=torch.long, device=device)
    bs = 8192 if dataset in ('assist', 'eedi') else 2048
    if verbose:
        sizes = train_df.groupby('ses_level').size().to_dict()
        by_raw = {ses_raw_of_idx[k]: int(v) for k, v in sorted(sizes.items())}
        print(f'    [ses] {num_ses} groups  idx->raw {ses_raw_of_idx}  '
              f'train sizes {by_raw}', flush=True)

    # ---------- Phase 1: warmup ----------
    uis_p, uis_n = build_tri_graph(ut, it, tl, q_matrix, nu, ni_orig, device)
    model = UnifiedCDModel(nu, ni_orig, ns, dim, aggr=aggr).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCELoss()
    nt = len(ut)
    for _ in range(warmup_epochs):
        model.train()
        perm = torch.randperm(nt, device=device)
        ush, ish, lsh = ut[perm], it[perm], tl[perm]
        for i in range(0, nt, bs):
            opt.zero_grad()
            ub, ib, lb = ush[i:i + bs], ish[i:i + bs], lsh[i:i + bs]
            crit(model(uis_p, uis_n, ub, ib, q_matrix.to(device)[ib]), lb).backward()
            opt.step()

    # ---------- Phase 2: virtual nodes ----------
    model.eval()
    with torch.no_grad():                       # no graph is needed for inference-only calls
        item_emb = model.get_item_emb(uis_p, uis_n)[:ni_orig]
        # RAW rows of the same warm-up model: same scale as the embedding table, so
        # Eq. (19) applied to these produces a valid identity vector for the virtual
        # item (the propagated repr is ~23x larger and is kept only for comparison).
        if hasattr(model.enc, 'emb'):
            raw_item_emb = model.enc.emb.weight[nu:nu + ni_orig].clone()
        else:
            raw_item_emb = item_emb
        raw_de = model.de.weight[:ni_orig].clone()

    ga = train_df.groupby('ses_level')['score'].mean()
    gm = ga.mean()
    user_ses = train_df.groupby('user_id')['ses_level'].first().to_dict()
    # raw-value view of the same map: `ses_min` is documented in RAW space (it exists to
    # drop the `-1` "unknown" stratum), so it must not be compared against group ids.
    user_ses_raw = train_df.groupby('user_id')['ses_raw'].first().to_dict()

    # Per-student under-prediction gap, measured on the warm-up model's own outputs.
    # gap_u = mean_{(i,j) in D_u, r=1} p_hat  -  p_hat_u   (TPR-proxy shortfall)
    # i.e. how much worse the model recalls THIS student's correct responses than it
    # does for an average student. Used by candidate='gap' to decide who receives the
    # supplementary positive virtual interactions. No protected attribute involved.
    user_gap = {}
    if cfg.get('candidate') == 'gap':
        model.eval()
        with torch.no_grad():
            preds_w = []
            for j in range(0, nt, 8192):
                preds_w.append(model(uis_p, uis_n, ut[j:j + 8192], it[j:j + 8192],
                                     q_matrix.to(device)[it[j:j + 8192]]).cpu())
            pw = torch.cat(preds_w).numpy()
        uw = ut.cpu().numpy(); rw = tl.cpu().numpy() > 0.5
        per_u_corr = {}
        for k in range(len(uw)):
            if rw[k]:
                per_u_corr.setdefault(uw[k], []).append(pw[k])
        tpr_u = {u: float(np.mean(v)) for u, v in per_u_corr.items()}
        if tpr_u:
            cohort = float(np.mean(list(tpr_u.values())))
            user_gap = {u: cohort - v for u, v in tpr_u.items()}
            if verbose:
                npos = sum(1 for v in user_gap.values() if v > 0)
                print(f'    [gap] cohort TPR-proxy={cohort:.4f}; '
                      f'{npos}/{len(user_gap)} students below it -> positive pool',
                      flush=True)

    if not cfg['use_virtual'] or cfg['virtual_mode'] == 'none':
        expanded_q, pos_e, neg_e = q_matrix, [], []
        n_pos = n_neg = 0
        ni_total, n_edges, v_parents = ni_orig, 0, []
    else:
        (expanded_q, pos_e, neg_e, n_pos, n_neg, ni_total, n_edges,
         v_parents) = generate_virtual(
            train_df, q_matrix, ni_orig, item_emb, user_ses, ga, gm,
            max_edge_ratio=max_edge_ratio, mode=cfg['virtual_mode'],
            pairing=cfg['pairing'], candidate=cfg['candidate'],
            ranking=cfg['ranking'], ranking_type=cfg['ranking_type'],
            share=cfg['share'], seed=seed, alloc=cfg.get('alloc', 'edge'),
            deg_cap=int(cfg.get('deg_cap', 0)),
            virtual_nodes=cfg.get('virtual_nodes', 'pair'),
            user_gap=user_gap,
            pair_rule=cfg.get('pair_rule', 'separate'),
            ses_min=cfg.get('ses_min'),
            user_ses_raw=user_ses_raw,
            virt_cap_frac=cfg.get('virt_cap_frac'),
            virt_cap_frac_neg=cfg.get('virt_cap_frac_neg'),
            pool_frac=cfg.get('pool_frac'),
            virtual_repeat=int(cfg.get('virtual_repeat', 1)),
            neg_fill=float(cfg.get('neg_fill', 0.0)))

    # append virtual interactions
    # keep the real-only arrays: the three-channel design puts virtual edges in their
    # OWN subgraph instead of folding them into the correct / incorrect ones.
    real_ut, real_it, real_tl = ut.clone(), it.clone(), tl.clone()
    is_virtual = torch.zeros(nt, dtype=torch.bool, device=device)
    for edges, lab in ((pos_e, 1), (neg_e, 0)):
        if not edges:
            continue
        vu = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device)
        vi = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device)
        vs = torch.tensor([user_ses.get(e[0], 0) for e in edges], dtype=torch.long, device=device)
        ut = torch.cat([ut, vu]); it = torch.cat([it, vi])
        tl = torch.cat([tl, torch.full((len(vu),), float(lab), device=device)])
        school = torch.cat([school, vs])
        is_virtual = torch.cat([is_virtual, torch.ones(len(vu), dtype=torch.bool, device=device)])

    uis_p2, uis_n2 = graph(ut, it, tl, expanded_q, ni_total)

    # ---------- optional WEIGHTED knowledge edges (Eq. 20) ----------
    # The parents share at least one concept, but their q-rows may be multi-label, so
    # Q_v = (Q_a + Q_b)/2 can carry FRACTIONAL weights on concepts that only one parent
    # has. By default those are turned into unweighted edges by torch.nonzero;
    # q_weighted=True keeps the value as the edge weight in the normalised propagation.
    wp2 = wn2 = None
    if cfg.get('q_weighted'):
        uis_p2, uis_n2, wp2, wn2 = build_tri_graph(
            ut, it, tl, expanded_q, nu, ni_total, device, with_weights=True)
        if verbose:
            nfrac = int(((wp2 < 0.999) & (wp2 > 0.001)).sum())
            print(f'    [q_weighted] knowledge edges with 0<w<1: {nfrac}', flush=True)

    # --- weight transfer from the warm-up model ---
    # The embedding tables are copied elementwise (by block: students / real exercises /
    # concepts, see transfer_warmup_weights); `transfer` decides whether the difficulty
    # table and the prediction heads are inherited too or start from scratch.
    if ni_total == ni_orig:
        model2 = model                       # keep the trained model as-is
    else:
        model2 = UnifiedCDModel(nu, ni_total, ns, dim, aggr=aggr).to(device)
        old, new = model.state_dict(), model2.state_dict()
        transfer_warmup_weights(old, new, cfg.get('transfer', 'all'),
                                nu, ni_orig, ni_total, ns)
        model2.load_state_dict(new)

        # --- Eq. (19): h_vnew = alpha * h_ja + (1 - alpha) * h_jb ------------------
        # The paper interpolates each virtual exercise's representation from the two
        # parent exercises', and section 4.4 states this is what stops virtual
        # interactions from becoming "out-of-domain noise due to random initialization".
        #
        # EMBEDDING TABLE LAYOUT IS [students (nu), exercises (ni_total), concepts (ns)],
        # so the virtual exercise with item id (ni_orig + v) lives at table row
        # nu + ni_orig + v.
        #
        # virtual_init:
        #   'random'      : leave the fresh Xavier row (previous default)
        #   'interp_raw'  : 0.5*(raw emb of j_a) + 0.5*(raw emb of j_b)  <- same SCALE
        #                   as the table, so the mixture is a valid identity vector
        #   'interp'      : 0.5*(propagated repr of j_a) + 0.5*(propagated repr of j_b)
        #                   (kept for comparison; ~23x larger scale than the table)
        # The difficulty row `de` is interpolated the same way, because with
        # bce_virtual='exclude' it otherwise receives zero gradient forever.
        vi = cfg.get('virtual_init', 'random')
        if vi in ('interp', 'interp_raw') and v_parents and hasattr(model2.enc, 'emb'):
            src = item_emb if vi == 'interp' else raw_item_emb
            # alpha of Eq. (19): h_vnew = alpha*h_ja + (1-alpha)*h_jb
            al = float(cfg.get('alpha_eq19', 0.5))
            with torch.no_grad():
                w = model2.enc.emb.weight
                n_done = 0
                for v, (ja, jb) in enumerate(v_parents):
                    row = nu + ni_orig + v          # <- inside the ITEM block
                    if row < w.size(0):
                        w[row] = al * src[ja] + (1.0 - al) * src[jb]
                        n_done += 1
                n_de = 0
                if cfg.get('virtual_init_de', True):
                    dw = model2.de.weight
                    for v, (ja, jb) in enumerate(v_parents):
                        r = ni_orig + v              # `de` is indexed by item id
                        if r < dw.size(0):
                            dw[r] = al * raw_de[ja] + (1.0 - al) * raw_de[jb]
                            n_de += 1
            if verbose:
                print(f'    [Eq.19] {vi}: interpolated {n_done}/{len(v_parents)} virtual '
                      f'embedding rows and {n_de} difficulty rows '
                      f'(scale: src norm={src.norm(dim=1).mean():.3f}, '
                      f'table norm={w.norm(dim=1).mean():.3f})', flush=True)

    if wp2 is not None:
        model2.set_weights(wp2, wn2)

    opt = torch.optim.Adam(model2.parameters(), lr=lr)
    include_virtual_bce = (cfg['bce_virtual'] == 'include')
    pool = torch.arange(len(ut), device=device)
    nt = len(pool)

    # ---------- Phase 3 ----------
    for _ep in range(epochs - warmup_epochs):
        model2.train()
        perm = pool[torch.randperm(nt, device=device)]
        ush, ish, lsh = ut[perm], it[perm], tl[perm]
        ssh, vsh = school[perm], is_virtual[perm]
        for i in range(0, nt, bs):
            opt.zero_grad()
            ub, ib, lb = ush[i:i + bs], ish[i:i + bs], lsh[i:i + bs]
            sb, vb = ssh[i:i + bs], vsh[i:i + bs]
            preds = model2(uis_p2, uis_n2, ub, ib, expanded_q.to(device)[ib])
            real = ~vb
            if include_virtual_bce:
                loss = crit(preds, lb)
            else:
                loss = crit(preds[real], lb[real]) if real.sum() else crit(preds, lb)
            if cfg['beta'] > 0 and real.sum() >= 10:
                # PDA on the REAL interactions only: the VEG samples are synthetic.
                loss = loss + cfg['beta'] * multi_group_cs_loss(
                    preds[real], sb[real],
                    strategy=cfg.get('pda_strategy', 'min_max'), sigma=1.0)
            if cfg['use_orth']:
                se = model2.get_student_emb(uis_p2, uis_n2, ub)
                if cfg.get('orth_mode', 'centroid') == 'cs':
                    loss = loss + cfg['lambda_orth'] * ses_cs_loss(se, sb, num_ses)
                else:
                    loss = loss + cfg['lambda_orth'] * ses_ortho_loss(se, sb, num_ses)
            loss.backward()
            opt.step()

    # ---------- eval ----------
    model2.eval()
    with torch.no_grad():
        ue = torch.tensor(test_df['user_id'].values, device=device)
        ie_ = torch.tensor(test_df['item_id'].values, device=device)
        out = []
        for j in range(0, len(ue), bs):
            out.append(model2(uis_p2, uis_n2, ue[j:j + bs], ie_[j:j + bs],
                              expanded_q.to(device)[ie_[j:j + bs]]).cpu())
        probs = torch.cat(out).numpy()

    if save_probs:
        # Per-row probabilities (the CSV keeps only aggregate metrics).  The train rows go
        # through the same frozen graph, so any per-group post-processing can be fitted on
        # train and applied to test without touching the test labels.
        os.makedirs(save_probs, exist_ok=True)
        _tr = []
        with torch.no_grad():
            for j in range(0, len(real_ut), 8192):
                _tr.append(model2(uis_p2, uis_n2, real_ut[j:j + 8192],
                                  real_it[j:j + 8192],
                                  expanded_q.to(device)[real_it[j:j + 8192]]).cpu())
        np.savez_compressed(
            os.path.join(save_probs,
                         f'probs_{dataset}_{tag or "base"}_s{seed}.npz'),
            tr_u=train_df['user_id'].values, tr_i=train_df['item_id'].values,
            tr_y=train_df['score'].values.astype(np.float32),
            tr_g=train_df['ses_level'].values, tr_p=torch.cat(_tr).numpy(),
            te_u=test_df['user_id'].values, te_i=test_df['item_id'].values,
            te_y=test_df['score'].values.astype(np.float32),
            te_g=test_df['ses_level'].values, te_p=probs)

    r = compute_metrics(test_df, probs, binarize=dataset.startswith('slp'))
    r.update(dataset=dataset, seed=seed, aggr=aggr,
             n_virtual_pos=n_pos,
             n_virtual_neg=n_neg, n_virtual_edges=n_edges, ni_total=ni_total,
             # these are run_one arguments rather than cfg keys, so they are recorded
             # here to make every row self-describing
             epochs=epochs, warmup_epochs=warmup_epochs, lr=lr,
             max_edge_ratio=max_edge_ratio, tag=tag)
    r.update({f'cfg_{k}': v for k, v in cfg.items()})
    if verbose:
        print(f"  seed={seed} AUC={r['AUC']:.4f} ACC={r['ACC']:.4f} F1={r['F1']:.4f} "
              f"EOD={r['EOD']:.4f} SP={r['SP']:.4f} (pos={n_pos} neg={n_neg} "
              f"vedges={n_edges})", flush=True)
    return r


# ==========================================================================
#  Shipped configuration (the setting used for the paper's main table)
# ==========================================================================
# The terms that are tunable per dataset are also exposed on the command line; the
# per-dataset optima are tabulated in configs/BEST_PARAMS.md.
CONFIG = dict(
    use_virtual=True, virtual_mode='both', pair_rule='shared', virt_cap_frac=0.3,
    virtual_init='interp_raw', bce_virtual='include', transfer='emb_only',
    alpha_eq19=0.5, pool_frac=1.0,
    use_orth=True, lambda_orth=0.5, beta=0.8, pda_strategy='global',
    candidate='perf', pairing='concept', ranking='cooc', ranking_type='cooc',
    share=0.5, alloc='edge', dim=32, no_knowledge=False,
)


def main():
    ap = argparse.ArgumentParser(description='BDCD reference implementation.')
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--data_root', default='./data',
                    help='directory holding <dataset>/{response,node_features,q_matrix}.csv')
    ap.add_argument('--out_dir', default='./results')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--seed0', type=int, default=800)
    ap.add_argument('--seeds', default=None,
                    help='explicit comma-separated seed list; overrides --runs/--seed0')
    ap.add_argument('--epochs', type=int, default=101)
    ap.add_argument('--warmup_epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=0.002)
    ap.add_argument('--aggr', default=None,
                    help="read-out; default 'last' on PISA and 'mean' elsewhere")
    ap.add_argument('--max_edge_ratio', type=float, default=0.2,
                    help='global cap on the number of virtual edges, as a fraction of the '
                         'real interactions')
    # ---- the hyper-parameters discussed in the paper ---------------------------------
    ap.add_argument('--rho', type=float, default=None,
                    help='per-student dose cap (virt_cap_frac): at most this fraction of '
                         'the real edges of the same label may be replaced by virtual '
                         'edges')
    ap.add_argument('--beta', type=float, default=None, help='PDA weight')
    ap.add_argument('--lambda_orth', type=float, default=None, help='RCA weight')
    ap.add_argument('--alpha_eq19', type=float, default=None,
                    help='Eq. (19) interpolation coefficient')
    ap.add_argument('--pool_frac', type=float, default=None,
                    help='candidate parent-pair pool, as a fraction of all pairs')
    ap.add_argument('--pda_strategy', default=None,
                    choices=['min_max', 'global', 'pairwise'])
    ap.add_argument('--tag', default='', help='suffix for the output filename')
    ap.add_argument('--save_probs', default=None,
                    help='directory for a per-row probability dump (train + test)')
    a = ap.parse_args()

    cfg = dict(CONFIG)
    for _k, _v in (('beta', a.beta), ('lambda_orth', a.lambda_orth),
                   ('virt_cap_frac', a.rho), ('pda_strategy', a.pda_strategy),
                   ('alpha_eq19', a.alpha_eq19), ('pool_frac', a.pool_frac)):
        if _v is not None:
            cfg[_k] = _v
    data_dir = os.path.join(a.data_root, a.dataset)
    os.makedirs(a.out_dir, exist_ok=True)
    print(f'[{a.dataset}] cfg={cfg}', flush=True)

    seeds = ([int(s) for s in a.seeds.split(',')] if a.seeds
             else [a.seed0 + k for k in range(a.runs)])
    rows = [run_one(a.dataset, data_dir, seed, cfg, gpu=a.gpu,
                    warmup_epochs=a.warmup_epochs, epochs=a.epochs, lr=a.lr,
                    aggr=a.aggr, max_edge_ratio=a.max_edge_ratio, tag=a.tag,
                    save_probs=a.save_probs)
            for seed in seeds]
    df = pd.DataFrame(rows)
    suffix = f'__{a.tag}' if a.tag else ''
    out = f'{a.out_dir}/BDCD_{a.dataset}{suffix}.csv'
    df.to_csv(out, index=False)
    print(f'=> {out}')
    for m in ['AUC', 'ACC', 'F1', 'EO', 'EOD', 'AOD', 'SP']:
        print(f'   {m}: {df[m].mean():.4f} +/- {df[m].std():.4f}')


if __name__ == '__main__':
    main()
