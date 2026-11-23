"""E-GraphSAGE encoder + Deep Graph Infomax (port of the authors' notebook 1, cells 23-27).

Module names and tensor shapes match the authors' code so that their released
`best_dgi.pkl` loads with strict=True (checked in smoke_test.py).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAGELayer(nn.Module):
    def __init__(self, ndim_in, edims, ndim_out):
        super().__init__()
        self.W_apply = nn.Linear(ndim_in + edims, ndim_out)
        self.W_edge = nn.Linear(128 * 2, 256)
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_uniform_(self.W_apply.weight, gain=gain)

    def node_update(self, g, nfeats, efeats):
        """Mean-aggregate incoming edge features, concat with node features, linear + ReLU."""
        import dgl.function as fn
        with g.local_scope():
            g.ndata["h"] = nfeats
            g.edata["h"] = efeats
            g.update_all(fn.copy_e("h", "m"), fn.mean("m", "h_neigh"))
            return F.relu(self.W_apply(torch.cat([g.ndata["h"], g.ndata["h_neigh"]], 2)))

    def forward(self, g, nfeats, efeats):
        h = self.node_update(g, nfeats, efeats)
        u, v = g.edges()
        edge = self.W_edge(torch.cat((h[u], h[v]), 2))
        return h, edge


class SAGE(nn.Module):
    def __init__(self, ndim_in, edim):
        super().__init__()
        self.layers = nn.ModuleList([SAGELayer(ndim_in, edim, 128)])

    def forward(self, g, nfeats, efeats, corrupt=False):
        if corrupt:  # DGI corruption: shuffle edge features across edges
            efeats = efeats[torch.randperm(g.number_of_edges())]
        for layer in self.layers:
            nfeats, e_feats = layer(g, nfeats, efeats)
        return nfeats.sum(1), e_feats.sum(1)


class Discriminator(nn.Module):
    def __init__(self, n_hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(n_hidden, n_hidden))
        bound = 1.0 / math.sqrt(n_hidden)
        self.weight.data.uniform_(-bound, bound)

    def forward(self, features, summary):
        return torch.matmul(features, torch.matmul(self.weight, summary))


class DGI(nn.Module):
    def __init__(self, ndim_in, edim):
        super().__init__()
        self.encoder = SAGE(ndim_in, edim)
        self.discriminator = Discriminator(256)
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, g, n_features, e_features):
        positive = self.encoder(g, n_features, e_features, corrupt=False)[1]
        negative = self.encoder(g, n_features, e_features, corrupt=True)[1]
        summary = torch.sigmoid(positive.mean(dim=0))
        positive = self.discriminator(positive, summary)
        negative = self.discriminator(negative, summary)
        l1 = self.loss(positive, torch.ones_like(positive))
        l2 = self.loss(negative, torch.zeros_like(negative))
        return l1 + l2


@torch.no_grad()
def embed_edges(encoder, g, chunk=200_000):
    """Edge embeddings (E,256) float32, identical to encoder(g, ...)[1] but computed in chunks
    into one preallocated array, so neither the (E,1,256) activation nor a second copy of the
    result ever exists (needed on a 7 GB laptop).

    Note: an edge's embedding is W_edge(concat(h[u], h[v])), a function of its two endpoint
    nodes only, so all flows between the same ordered pair of IPs get the same embedding."""
    layer = encoder.layers[0]
    h = layer.node_update(g, g.ndata["h"], g.edata["h"])
    u, v = g.edges()
    out = np.empty((len(u), layer.W_edge.out_features), dtype=np.float32)
    for i in range(0, len(u), chunk):
        out[i:i + chunk] = layer.W_edge(torch.cat((h[u[i:i + chunk]], h[v[i:i + chunk]]), 2)
                                        ).sum(1).numpy()
    return out
