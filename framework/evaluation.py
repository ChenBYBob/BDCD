"""Cauchy-Schwarz group-divergence losses used by BDCD's PDA term.

The prediction-distribution alignment (PDA) term of BDCD penalises the
Cauchy-Schwarz (CS) divergence between the predicted-score distribution of a
socio-economic group and the rest of the cohort.  CS divergence is a
kernel-based divergence between two sets of samples:

    CS(p, q) = log(mean K(p, p)) + log(mean K(q, q)) - 2 log(mean K(p, q))

with a Gaussian kernel ``K(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.  It is
zero for two identical distributions and grows as they separate, and it needs
no density estimator, which is what makes it usable on mini-batches.
"""
import itertools

import torch


def rbf_kernel(x, y, sigma=1.0):
    """Gaussian kernel matrix between two sets of one-dimensional predictions."""
    dist = torch.cdist(x, y, p=2) ** 2
    return torch.exp(-dist / (2 * sigma ** 2))


def cs_divergence_loss(preds_p, preds_q, sigma=1.0):
    """Cauchy-Schwarz divergence between two groups' predicted-score distributions.

    `preds_p` / `preds_q` are the predicted probabilities of the two groups.
    """
    if len(preds_p) == 0 or len(preds_q) == 0:
        return torch.tensor(0.0, device=preds_p.device)

    preds_p = preds_p.view(-1, 1)
    preds_q = preds_q.view(-1, 1)

    k_pp = rbf_kernel(preds_p, preds_p, sigma)
    k_qq = rbf_kernel(preds_q, preds_q, sigma)
    k_pq = rbf_kernel(preds_p, preds_q, sigma)

    term1 = torch.log(k_pp.mean() + 1e-8)
    term2 = torch.log(k_qq.mean() + 1e-8)
    term3 = 2 * torch.log(k_pq.mean() + 1e-8)

    return term1 + term2 - term3


def multi_group_cs_loss(preds, school_b, strategy='min_max', sigma=1.0):
    """Fairness penalty for K > 2 sensitive groups.

    strategy:
      'min_max'  - CS divergence between the two extreme groups (by mean prediction).
      'global'   - mean over groups of CS(group g, everybody else); this is the
                   setting BDCD ships.
      'global_weighted' - the same, weighted by each group's share of the batch.
      'pairwise' - mean over all group pairs of the pairwise CS divergence.

    Groups with fewer than 5 samples in the batch are skipped.
    """
    unique_schools = torch.unique(school_b)
    valid_schools = [s for s in unique_schools if (school_b == s).sum() >= 5]

    if len(valid_schools) < 2:
        return torch.tensor(0.0, device=preds.device)

    if strategy == 'min_max':
        school_means = {s.item(): preds[school_b == s].mean().item() for s in valid_schools}
        max_school = max(school_means, key=school_means.get)
        min_school = min(school_means, key=school_means.get)
        preds_max = preds[school_b == max_school]
        preds_min = preds[school_b == min_school]
        return cs_divergence_loss(preds_max, preds_min, sigma)

    elif strategy == 'global':
        total_cs_loss = 0.0
        for s in valid_schools:
            mask = (school_b == s)
            others_mask = ~mask
            if others_mask.sum() < 5:
                continue
            preds_s = preds[mask]
            preds_others = preds[others_mask]
            total_cs_loss += cs_divergence_loss(preds_s, preds_others, sigma)
        return total_cs_loss / len(valid_schools)

    elif strategy == 'global_weighted':
        total_cs_loss = 0.0
        for s in valid_schools:
            mask = (school_b == s)
            p_s = mask.float().mean()
            total_cs_loss += p_s * cs_divergence_loss(preds[mask], preds, sigma)
        return total_cs_loss

    elif strategy == 'pairwise':
        total_cs_loss = 0.0
        pairs = list(itertools.combinations(valid_schools, 2))
        for s1, s2 in pairs:
            preds_s1 = preds[school_b == s1]
            preds_s2 = preds[school_b == s2]
            total_cs_loss += cs_divergence_loss(preds_s1, preds_s2, sigma)
        return total_cs_loss / len(pairs)

    else:
        raise ValueError(f'unsupported strategy: {strategy}')
