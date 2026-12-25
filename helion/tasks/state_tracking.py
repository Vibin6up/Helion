"""State tracking (S_5 composition) and multi-hop directed graph reachability tasks."""

from __future__ import annotations

import numpy as np
import torch


# 8 generators of S_5 (permutations p where composition (a o b)[i] = a[b[i]])
_S5_GENERATORS = np.array(
    [
        [0, 1, 2, 3, 4],  # id (padding for shorter sequences)
        [1, 0, 2, 3, 4],  # swap (0, 1)
        [0, 2, 1, 3, 4],  # swap (1, 2)
        [0, 1, 3, 2, 4],  # swap (2, 3)
        [0, 1, 2, 4, 3],  # swap (3, 4)
        [1, 2, 3, 4, 0],  # 5-cycle
        [4, 0, 1, 2, 3],  # inverse 5-cycle
        [2, 0, 1, 4, 3],  # 3-cycle x swap
    ],
    dtype=np.int64,
)


def make_s5_composition_dataset(
    n_samples: int,
    seed: int,
    seq_len: int = 8,
    min_active_len: int = 3,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate S_5 group composition state-tracking data.

    Input: [N, 64] flattened one-hot sequence of `seq_len=8` generators from `_S5_GENERATORS`.
    Target: [N] int64 class in {0..4} = pi[0] (slot tracked from index 0 after composing full sequence).
    """
    rng = np.random.default_rng(seed)
    seq = np.zeros((n_samples, seq_len), dtype=np.int64)
    active_lens = rng.integers(min_active_len, seq_len + 1, size=n_samples)
    for i in range(n_samples):
        L = int(active_lens[i])
        seq[i, :L] = rng.integers(1, 8, size=L)

    # Compose pi = g_{t_{L-1}} o ... o g_{t_0}
    pi = np.tile(np.arange(5, dtype=np.int64), (n_samples, 1))
    for t in range(seq_len):
        g = _S5_GENERATORS[seq[:, t]]  # [N, 5]
        pi = g[np.arange(n_samples)[:, None], pi]

    x_oh = np.zeros((n_samples, seq_len, 8), dtype=np.float32)
    idx_n = np.arange(n_samples)[:, None]
    idx_t = np.arange(seq_len)[None, :]
    x_oh[idx_n, idx_t, seq] = 1.0
    x = torch.from_numpy(x_oh.reshape(n_samples, 64)).to(device=device)
    y = torch.from_numpy(pi[:, 0].copy()).to(device=device, dtype=torch.long)
    return x, y


def make_graph_reachability_dataset(
    n_samples: int,
    seed: int,
    n_nodes: int = 8,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate directed 8-node graph shortest-path distance classification data.

    Input: [N, 64] adjacency matrix (src=0, dst=7, diagonal cleared except markers at (0,0)=+1, (7,7)=-1).
    Target: [N] int64 class in {0..5}:
      0 -> unreachable, 1 -> dist 1, 2 -> dist 2, 3 -> dist 3, 4 -> dist 4, 5 -> dist >= 5.
    """
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_samples, n_nodes, n_nodes), dtype=np.float32)
    ys = np.zeros((n_samples,), dtype=np.int64)

    # Mix sparse/medium edge densities so all hop counts (including unreachable) are well represented
    probs = np.array([0.08, 0.14, 0.20, 0.28, 0.38], dtype=np.float32)
    for i in range(n_samples):
        p = float(probs[i % len(probs)])
        adj = (rng.random((n_nodes, n_nodes)) < p).astype(np.float32)
        np.fill_diagonal(adj, 0.0)

        # BFS from node 0 to node 7
        dist = [-1] * n_nodes
        dist[0] = 0
        queue = [0]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in range(n_nodes):
                if adj[u, v] > 0.5 and dist[v] == -1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        d = dist[n_nodes - 1]
        if d < 0:
            cls = 0
        elif d >= 5:
            cls = 5
        else:
            cls = d

        adj[0, 0] = 1.0
        adj[n_nodes - 1, n_nodes - 1] = -1.0
        xs[i] = adj
        ys[i] = cls

    x = torch.from_numpy(xs.reshape(n_samples, 64)).to(device=device)
    y = torch.from_numpy(ys).to(device=device, dtype=torch.long)
    return x, y
