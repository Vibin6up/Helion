"""Full 8x8 Othello engine, depth-2 alpha-beta negamax oracle, and BatchedMCTSPlayer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

_N = 8
_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

_POS_W = np.array(
    [
        [100, -20, 10,  5,  5, 10, -20, 100],
        [-20, -40, -2, -2, -2, -2, -40, -20],
        [ 10,  -2,  5,  1,  1,  5,  -2,  10],
        [  5,  -2,  1,  0,  0,  1,  -2,   5],
        [  5,  -2,  1,  0,  0,  1,  -2,   5],
        [ 10,  -2,  5,  1,  1,  5,  -2,  10],
        [-20, -40, -2, -2, -2, -2, -40, -20],
        [100, -20, 10,  5,  5, 10, -20, 100],
    ],
    dtype=np.float32,
)


def initial_board_8x8() -> list[int]:
    b = [0] * (_N * _N)
    b[3 * _N + 3] = -1
    b[3 * _N + 4] = 1
    b[4 * _N + 3] = 1
    b[4 * _N + 4] = -1
    return b


def legal_moves_and_flips_8x8(board: list[int], player: int) -> list[tuple[int, list[int]]]:
    opp = -player
    moves: list[tuple[int, list[int]]] = []
    for r in range(_N):
        r_off = r * _N
        for c in range(_N):
            if board[r_off + c] != 0:
                continue
            flips: list[int] = []
            for dr, dc in _DIRS:
                rr, cc = r + dr, c + dc
                line: list[int] = []
                while 0 <= rr < _N and 0 <= cc < _N:
                    cell = board[rr * _N + cc]
                    if cell == opp:
                        line.append(rr * _N + cc)
                    elif cell == player:
                        if line:
                            flips.extend(line)
                        break
                    else:
                        break
                    rr += dr
                    cc += dc
            if flips:
                moves.append((r_off + c, flips))
    return moves


def apply_move_8x8(board: list[int], move: int, flips: list[int], player: int) -> list[int]:
    nb = board.copy()
    nb[move] = player
    for idx in flips:
        nb[idx] = player
    return nb


def static_eval_8x8(board: list[int], player: int) -> float:
    pos = 0.0
    disc = 0
    for i, cell in enumerate(board):
        if cell == 0:
            continue
        disc += cell
        pos += cell * float(_POS_W.flat[i])
    mob_s = len(legal_moves_and_flips_8x8(board, player))
    mob_o = len(legal_moves_and_flips_8x8(board, -player))
    return player * (pos + 0.5 * disc) + 5.0 * (mob_s - mob_o)


def negamax_8x8(board: list[int], player: int, depth: int = 2, alpha: float = -1e9, beta: float = 1e9) -> float:
    if depth == 0:
        return static_eval_8x8(board, player)
    moves = legal_moves_and_flips_8x8(board, player)
    if not moves:
        opp_moves = legal_moves_and_flips_8x8(board, -player)
        if not opp_moves:
            return float(player * sum(board) * 20.0)
        return -negamax_8x8(board, -player, depth - 1, -beta, -alpha)
    best = -1e9
    for mv, flips in moves:
        nb = apply_move_8x8(board, mv, flips, player)
        val = -negamax_8x8(nb, -player, depth - 1, -beta, -alpha)
        if val > best:
            best = val
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best


def encode_board_8x8_64(board: list[int], player: int) -> np.ndarray:
    """Exact 64-float canonical board encoding (+1 self, -1 opp, 0 empty)."""
    arr = np.asarray(board, dtype=np.float32)
    return arr * float(player)


def make_othello_8x8_dataset(
    n_samples: int,
    seed: int,
    depth: int = 2,
    min_ply: int = 6,
    max_ply: int = 44,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_samples, 64), dtype=np.float32)
    ys = np.zeros((n_samples,), dtype=np.float32)
    count = 0
    while count < n_samples:
        board = initial_board_8x8()
        player = 1
        target_ply = int(rng.integers(min_ply, max_ply + 1))
        for _ in range(target_ply):
            moves = legal_moves_and_flips_8x8(board, player)
            if not moves:
                if not legal_moves_and_flips_8x8(board, -player):
                    break
                player = -player
                continue
            mv, flips = moves[int(rng.integers(0, len(moves)))]
            board = apply_move_8x8(board, mv, flips, player)
            player = -player
        if not legal_moves_and_flips_8x8(board, player) and not legal_moves_and_flips_8x8(board, -player):
            continue
        xs[count] = encode_board_8x8_64(board, player)
        raw = negamax_8x8(board, player, depth=depth)
        ys[count] = float(np.tanh(raw / 60.0))
        count += 1
    return (
        torch.from_numpy(xs).to(device=device),
        torch.from_numpy(ys).to(device=device, dtype=torch.float32),
    )


@dataclass
class _MCTSNode:
    board: list[int]
    player: int
    parent: _MCTSNode | None = None
    move_taken: tuple[int, list[int]] | None = None
    untried: list[tuple[int, list[int]]] = field(default_factory=list)
    children: list[_MCTSNode] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0  # from parent's perspective (value of choosing this node)
    is_terminal: bool = False
    is_pass: bool = False


class BatchedMCTSPlayer:
    """Closed-loop UCB1/PUCT MCTS with batched GPU leaf evaluation and 100% legality."""

    def __init__(
        self,
        eval_fn: Callable[[torch.Tensor], torch.Tensor],
        n_simulations: int = 64,
        batch_size: int = 8,
        c_uct: float = 1.25,
    ) -> None:
        self.eval_fn = eval_fn
        self.n_simulations = int(n_simulations)
        self.batch_size = int(batch_size)
        self.c_uct = float(c_uct)
        self.total_evals = 0

    def _make_node(
        self,
        board: list[int],
        player: int,
        parent: _MCTSNode | None = None,
        move_taken: tuple[int, list[int]] | None = None,
    ) -> _MCTSNode:
        mvs = legal_moves_and_flips_8x8(board, player)
        is_pass = False
        is_term = False
        if not mvs:
            opp_mvs = legal_moves_and_flips_8x8(board, -player)
            if not opp_mvs:
                is_term = True
            else:
                is_pass = True
        return _MCTSNode(
            board=board,
            player=player,
            parent=parent,
            move_taken=move_taken,
            untried=mvs,
            is_terminal=is_term,
            is_pass=is_pass,
        )

    def _select_child(self, node: _MCTSNode) -> _MCTSNode:
        log_n = math.log(max(node.visits, 1))
        best_c = node.children[0]
        best_s = -1e9
        for ch in node.children:
            if ch.visits == 0:
                return ch
            q = ch.value_sum / ch.visits
            u = self.c_uct * math.sqrt(log_n / ch.visits)
            s = q + u
            if s > best_s:
                best_s = s
                best_c = ch
        return best_c

    def choose_move(self, board: list[int], player: int, rng: np.random.Generator) -> tuple[int, list[int]]:
        root = self._make_node(board, player)
        assert not root.is_terminal and not root.is_pass
        if len(root.untried) == 1:
            return root.untried[0]

        sims_done = 0
        while sims_done < self.n_simulations:
            batch_leaves: list[_MCTSNode] = []
            batch_feats: list[np.ndarray] = []
            b_target = min(self.batch_size, self.n_simulations - sims_done)

            for _ in range(b_target):
                node = root
                # Selection
                while not node.is_terminal and not node.untried and (node.children or node.is_pass):
                    if node.is_pass:
                        if not node.children:
                            child = self._make_node(node.board, -node.player, parent=node)
                            node.children.append(child)
                        node = node.children[0]
                    else:
                        node = self._select_child(node)
                # Expansion
                if not node.is_terminal and node.untried:
                    idx = int(rng.integers(0, len(node.untried)))
                    mv, fl = node.untried.pop(idx)
                    nb = apply_move_8x8(node.board, mv, fl, node.player)
                    node = self._make_node(nb, -node.player, parent=node, move_taken=(mv, fl))
                    node.parent.children.append(node)  # type: ignore[union-attr]
                elif node.is_pass and not node.children:
                    child = self._make_node(node.board, -node.player, parent=node)
                    node.children.append(child)
                    node = child

                if node.is_terminal:
                    # Exact terminal disc outcome from node.player's perspective
                    diff = node.player * sum(node.board)
                    term_v = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
                    self._backprop(node, term_v)
                else:
                    batch_leaves.append(node)
                    batch_feats.append(encode_board_8x8_64(node.board, node.player))
                sims_done += 1

            if batch_leaves:
                x = torch.from_numpy(np.stack(batch_feats, axis=0)).cuda()
                with torch.no_grad():
                    vals = self.eval_fn(x).detach().float().cpu().numpy()
                self.total_evals += len(batch_leaves)
                for leaf, v in zip(batch_leaves, vals):
                    self._backprop(leaf, float(v))

        # Choose most-visited child (standard MCTS robustness)
        best_child = max(root.children, key=lambda c: (c.visits, c.value_sum / max(c.visits, 1)))
        assert best_child.move_taken is not None
        return best_child.move_taken

    @staticmethod
    def _backprop(node: _MCTSNode, leaf_value_for_node_player: float) -> None:
        cur: _MCTSNode | None = node
        v = leaf_value_for_node_player
        while cur is not None:
            cur.visits += 1
            # value_sum is from parent's perspective (opposite of cur.player if players alternated)
            if cur.parent is not None:
                cur.value_sum += -v if (cur.parent.player != cur.player) else v
                v = -v if (cur.parent.player != cur.player) else v
            cur = cur.parent
