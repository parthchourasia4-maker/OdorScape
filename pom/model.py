"""MPNN Principal Odor Map model in pure PyTorch.

Mirrors OpenPOM's MPNNPOM (DGL + dgllife) layer for layer:
  1. Node projection  Linear(134 -> H) + ReLU
  2. T rounds of NNConv (edge-conditioned weights, sum aggregation, residual) + ReLU, then a GRU update
  3. Readout: each atom sums [h_src || proj(edge)] over incoming bonds ("radius-0 combination")
  4. Set2Set pooling (LSTM attention over atoms)
  5. FFN with BatchNorm; the penultimate 256-d layer is the Principal Odor Map embedding
  6. Sigmoid over 138 odor descriptors
"""
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .featurize import ATOM_FDIM, BOND_FDIM, MolGraph


# --------------------------------------------------------------------------- batching
class GraphBatch:
    def __init__(self, graphs: Sequence[MolGraph], device="cpu"):
        xs, eis, eas, batch = [], [], [], []
        offset = 0
        for i, g in enumerate(graphs):
            n = g.x.shape[0]
            xs.append(g.x)
            eis.append(g.edge_index + offset)
            eas.append(g.edge_attr)
            batch.append(np.full(n, i, dtype=np.int64))
            offset += n
        self.x = torch.from_numpy(np.concatenate(xs)).to(device)
        self.edge_index = torch.from_numpy(np.concatenate(eis, axis=1)).to(device)
        self.edge_attr = torch.from_numpy(np.concatenate(eas)).to(device)
        self.batch = torch.from_numpy(np.concatenate(batch)).to(device)
        self.num_graphs = len(graphs)
        self.num_nodes = offset


def scatter_sum(src, index, dim_size):
    out = torch.zeros((dim_size,) + src.shape[1:], dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def segment_softmax(scores, index, num_segments):
    # numerically-stable softmax within each graph
    max_per = torch.full((num_segments,), -1e30, device=scores.device, dtype=scores.dtype)
    max_per = max_per.scatter_reduce(0, index, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - max_per[index])
    denom = scatter_sum(ex, index, num_segments)
    return ex / (denom[index] + 1e-16)


# --------------------------------------------------------------------------- layers
class NNConv(nn.Module):
    """Edge-conditioned convolution (Gilmer et al. 2017), DGL NNConv semantics."""

    def __init__(self, in_feats, out_feats, edge_func, residual=True):
        super().__init__()
        self.in_feats, self.out_feats = in_feats, out_feats
        self.edge_func = edge_func
        self.residual = residual
        self.res_fc = nn.Identity() if in_feats == out_feats else nn.Linear(in_feats, out_feats, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feats))

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        W = self.edge_func(edge_attr).view(-1, self.in_feats, self.out_feats)
        msg = torch.bmm(h[src].unsqueeze(1), W).squeeze(1)
        out = scatter_sum(msg, dst, h.shape[0])
        if self.residual:
            out = out + self.res_fc(h)
        return out + self.bias


class MPNNGNN(nn.Module):
    def __init__(self, node_in, edge_in, node_out, edge_hidden, steps, residual=True):
        super().__init__()
        self.project_node_feats = nn.Sequential(nn.Linear(node_in, node_out), nn.ReLU())
        self.steps = steps
        edge_net = nn.Sequential(
            nn.Linear(edge_in, edge_hidden), nn.ReLU(), nn.Linear(edge_hidden, node_out * node_out)
        )
        self.gnn_layer = NNConv(node_out, node_out, edge_net, residual=residual)
        self.gru = nn.GRU(node_out, node_out)

    def forward(self, x, edge_index, edge_attr):
        h = self.project_node_feats(x)
        hidden = h.unsqueeze(0)
        for _ in range(self.steps):
            h = F.relu(self.gnn_layer(h, edge_index, edge_attr))
            h, hidden = self.gru(h.unsqueeze(0), hidden)
            h = h.squeeze(0)
        return h


class Set2Set(nn.Module):
    def __init__(self, input_dim, n_iters, n_layers):
        super().__init__()
        self.input_dim, self.n_iters, self.n_layers = input_dim, n_iters, n_layers
        self.lstm = nn.LSTM(2 * input_dim, input_dim, n_layers)

    def forward(self, feat, batch, num_graphs):
        d = self.input_dim
        h = (feat.new_zeros(self.n_layers, num_graphs, d), feat.new_zeros(self.n_layers, num_graphs, d))
        q_star = feat.new_zeros(num_graphs, 2 * d)
        for _ in range(self.n_iters):
            q, h = self.lstm(q_star.unsqueeze(0), h)
            q = q.view(num_graphs, d)
            e = (feat * q[batch]).sum(-1)
            alpha = segment_softmax(e, batch, num_graphs)
            readout = scatter_sum(feat * alpha.unsqueeze(-1), batch, num_graphs)
            q_star = torch.cat([q, readout], dim=-1)
        return q_star


class FFN(nn.Module):
    """OpenPOM CustomPositionwiseFeedForward (BatchNorm before every activation)."""

    def __init__(self, d_in, hidden: List[int], d_out, dropout):
        super().__init__()
        dims = [d_in] + hidden
        self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden))] + [nn.Linear(hidden[-1], d_out)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(h) for h in hidden])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        n = len(self.bns)
        for i in range(n - 1):
            x = self.drop(F.relu(self.bns[i](self.linears[i](x))))
        emb = self.linears[n - 1](x)
        x = self.drop(F.relu(self.bns[n - 1](emb)))
        return emb, self.linears[-1](x)


# --------------------------------------------------------------------------- model
DEFAULT_CONFIG = dict(
    node_out_feats=100,
    edge_hidden_feats=75,
    edge_out_feats=100,
    num_step_message_passing=5,
    num_step_set2set=3,
    num_layer_set2set=2,
    ffn_hidden_list=[392, 392],
    ffn_embeddings=256,
    ffn_dropout_p=0.12,
)


class MPNNPOM(nn.Module):
    def __init__(self, n_tasks, node_out_feats=100, edge_hidden_feats=75, edge_out_feats=100,
                 num_step_message_passing=5, num_step_set2set=3, num_layer_set2set=2,
                 ffn_hidden_list=(392, 392), ffn_embeddings=256, ffn_dropout_p=0.12):
        super().__init__()
        self.mpnn = MPNNGNN(ATOM_FDIM, BOND_FDIM, node_out_feats, edge_hidden_feats, num_step_message_passing)
        self.project_edge_feats = nn.Sequential(nn.Linear(BOND_FDIM, edge_out_feats), nn.ReLU())
        d = node_out_feats + edge_out_feats
        self.set2set = Set2Set(d, num_step_set2set, num_layer_set2set)
        self.ffn = FFN(2 * d, list(ffn_hidden_list) + [ffn_embeddings], n_tasks, ffn_dropout_p)

    def forward(self, g: GraphBatch):
        h = self.mpnn(g.x, g.edge_index, g.edge_attr)
        src, dst = g.edge_index
        msg = torch.cat([h[src], self.project_edge_feats(g.edge_attr)], dim=1)
        atom_repr = scatter_sum(msg, dst, g.num_nodes)
        mol = self.set2set(atom_repr, g.batch, g.num_graphs)
        emb, logits = self.ffn(mol)
        return torch.sigmoid(logits), logits, emb


def pom_loss(logits, labels, task_weights):
    """OpenPOM CustomMultiLabelLoss. DeepChem routes the *logits* (the output tagged 'loss')
    into it: per-task 2-class CE over [1 - z, z] (= logistic loss on 2z - 1), weighted by
    log(1 + imbalance_ratio), summed over tasks and averaged over the batch."""
    binary = torch.stack([1 - logits, logits], dim=1)               # [B, 2, T]
    ce = F.cross_entropy(binary, labels.long(), reduction="none")   # [B, T]
    return (ce * task_weights).sum(1).mean()


def regularization(model, coef=1e-5):
    """OpenPOM's L1 + L2 weight penalty on all non-bias parameters."""
    l1 = l2 = 0.0
    for name, p in model.named_parameters():
        if "bias" not in name:
            l1 = l1 + p.abs().sum()
            l2 = l2 + p.norm(2)
    return coef * (l1 + l2)
