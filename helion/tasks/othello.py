"""Fast 6x6 Othello board generator and depth-2 negamax tactical evaluator."""

from __future__ import annotations

import numpy as np
import torch

_N = 6
_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# Static positional weight matrix for 6x6 Othello (corners strong, X-squares risky)
_POS_W = np.array(
    [
        [10.0, -2.0, 2.0, 2.0, -2.0, 10.0],
        [-2.0, -4.0, 0.5, 0.5, -4.0, -2.0],
        [2.0, 0.5, 1.0, 1.0, 0.5, 2.0],
        [2.0, 0.5, 1.0, 1.0, 0.5, 2.0],
        [-2.0, -4.0, 0.5, 0.5, -4.0, -2.0],
        [10.0, -2.0, 2.0, 2.0, -2.0, 10.0],
    ],
    dtype=np.float32,
)

_CORNERS = ((0, 0), (0, 5), (5, 0), (5, 5))
_X_SQUARES = ((1, 1), (1, 4), (4, 1), (4, 4))
_C_SQUARES = ((0, 1), (1, 0), (0, 4), (1, 5), (4, 0), (5, 1), (4, 5), (5, 4))
_EDGES = (
    (0, 2), (0, 3), (5, 2), (5, 3),
    (2, 0), (3, 0), (2, 5), (3, 5),
)


def initial_board() -> list[int]:
    b = [0] * (_N * _N)
    # Center 2x2: (2,2)=-1, (2,3)=+1, (3,2)=+1, (3,3)=-1 (current player = +1)
    b[2 * _N + 2] = -1
    b[2 * _N + 3] = 1
    b[3 * _N + 2] = 1
    b[3 * _N + 3] = -1
    return b


def _legal_moves_and_flips(board: list[int], player: int) -> list[tuple[int, list[int]]]:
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


def _apply_move(board: list[int], move: int, flips: list[int], player: int) -> list[int]:
    nb = board.copy()
    nb[move] = player
    for idx in flips:
        nb[idx] = player
    return nb


def _static_eval(board: list[int], player: int) -> float:
    pos = 0.0
    disc = 0
    for i, cell in enumerate(board):
        if cell == 0:
            continue
        disc += cell
        pos += cell * float(_POS_W.flat[i])
    mob_self = len(_legal_moves_and_flips(board, player))
    mob_opp = len(_legal_moves_and_flips(board, -player))
    return player * (pos + 0.5 * disc) + 1.5 * (mob_self - mob_opp)


def negamax_eval(board: list[int], player: int, depth: int = 2, alpha: float = -1e9, beta: float = 1e9) -> float:
    if depth == 0:
        return _static_eval(board, player)
    moves = _legal_moves_and_flips(board, player)
    if not moves:
        opp_moves = _legal_moves_and_flips(board, -player)
        if not opp_moves:
            # Terminal board
            return float(player * sum(board) * 5.0)
        return -negamax_eval(board, -player, depth - 1, -beta, -alpha)
    best = -1e9
    for mv, flips in moves:
        nb = _apply_move(board, mv, flips, player)
        val = -negamax_eval(nb, -player, depth - 1, -beta, -alpha)
        if val > best:
            best = val
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best


def encode_board_64(board: list[int], player: int) -> np.ndarray:
    """Encode a 6x6 Othello board from `player`'s perspective into 64 float32 features."""
    feat = np.zeros(64, dtype=np.float32)
    canon = [cell * player for cell in board]
    feat[:36] = canon

    n_self = sum(1 for v in canon if v == 1)
    n_opp = sum(1 for v in canon if v == -1)
    n_empty = 36 - n_self - n_opp
    mob_self = len(_legal_moves_and_flips(board, player))
    mob_opp = len(_legal_moves_and_flips(board, -player))
    c_self = sum(1 for r, c in _CORNERS if canon[r * _N + c] == 1)
    c_opp = sum(1 for r, c in _CORNERS if canon[r * _N + c] == -1)

    feat[36] = n_self / 36.0
    feat[37] = n_opp / 36.0
    feat[38] = (n_self - n_opp) / 36.0
    feat[39] = n_empty / 36.0
    feat[40] = mob_self / 16.0
    feat[41] = mob_opp / 16.0
    feat[42] = c_self / 4.0
    feat[43] = c_opp / 4.0

    # Structural indicators (corners, X-squares, C-squares, edges) -> 4 + 4 + 8 + 4 = 20 features
    k = 44
    for r, c in _CORNERS:
        feat[k] = float(canon[r * _N + c])
        k += 1
    for r, c in _X_SQUARES:
        feat[k] = float(canon[r * _N + c])
        k += 1
    for r, c in _C_SQUARES:
        feat[k] = float(canon[r * _N + c])
        k += 1
    feat[60] = sum(canon[r * _N + c] for r, c in _EDGES[:4]) / 4.0
    feat[61] = sum(canon[r * _N + c] for r, c in _EDGES[4:]) / 4.0
    feat[62] = (mob_self - mob_opp) / 16.0
    feat[63] = 1.0 if (n_empty % 2 == 1) else -1.0
    return feat


def make_othello_6x6_dataset(
    n_samples: int,
    seed: int,
    depth: int = 2,
    min_ply: int = 4,
    max_ply: int = 24,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate 6x6 Othello positions labeled with tanh-scaled depth-2 negamax value in [-1, 1]."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_samples, 64), dtype=np.float32)
    ys = np.zeros((n_samples,), dtype=np.float32)

    count = 0
    while count < n_samples:
        board = initial_board()
        player = 1
        target_ply = int(rng.integers(min_ply, max_ply + 1))
        for ply in range(target_ply):
            moves = _legal_moves_and_flips(board, player)
            if not moves:
                if not _legal_moves_and_flips(board, -player):
                    break
                player = -player
                continue
            mv, flips = moves[int(rng.integers(0, len(moves)))]
            board = _apply_move(board, mv, flips, player)
            player = -player

        if not _legal_moves_and_flips(board, player) and not _legal_moves_and_flips(board, -player):
            continue
        xs[count] = encode_board_64(board, player)
        raw_val = negamax_eval(board, player, depth=depth)
        ys[count] = float(np.tanh(raw_val / 20.0))
        count += 1

    x = torch.from_numpy(xs).to(device=device)
    y = torch.from_numpy(ys).to(device=device, dtype=torch.float32)
    return x, y
