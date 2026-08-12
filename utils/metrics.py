import torch
import numpy as np

def compute_distance_matrix(qf, gf):
    return (1 - torch.mm(qf, gf.t())).numpy()

def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    all_cmc, all_AP = [], []
    for q in range(num_q):
        order = indices[q]
        keep = ~((g_pids[order] == q_pids[q]) & (g_camids[order] == q_camids[q]))
        raw = matches[q][keep]
        if not np.any(raw): continue
        cmc = raw.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        nr = raw.sum()
        cum = raw.cumsum()
        all_AP.append((np.array([cum[i]/(i+1.) for i in range(len(cum))]) * raw).sum() / nr)
    cmc = np.asarray(all_cmc).sum(0) / len(all_cmc)
    return cmc, np.mean(all_AP)
