"""Tournament agent for the COMP 424 Goblet Gobblers variant."""
from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, check_winner, top_view, LINES, state_key)
from constants import *
import time


class SearchTimeout(Exception):
    pass


@register_agent("student_agent3")
class StudentAgent3(Agent):
    """Iterative-deepening alpha-beta with tactical ordering and a transposition table."""
    WIN_SCORE = 1_000_000
    INF = 2_000_000

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent3"
        self.deadline = 0.0
        self.max_player = PLAYER_1
        self.min_player = PLAYER_2
        self.previous_best = None
        self.tt = {}
        self.killers = {}
        self.history = {}
        self.nodes = 0
        self.cell_weight = {}
        for line in LINES[WIN_LENGTH]:
            for cell in line:
                self.cell_weight[cell] = self.cell_weight.get(cell, 0) + 1

    def _check_time(self):
        self.nodes += 1
        # Checking only every few dozen nodes is unsafe: one node can order a
        # large move list and substantially overrun the two-second limit.
        if (self.nodes & 7) == 0 and time.perf_counter() >= self.deadline:
            raise SearchTimeout

    @staticmethod
    def _make(board, reserves, player, move):
        """Apply an already validated move without repeating framework checks."""
        if move.src is None:
            reserves[player, move.size] -= 1
        else:
            board[move.src[0], move.src[1], move.size] = EMPTY
        board[move.dest[0], move.dest[1], move.size] = player

    @staticmethod
    def _unmake(board, reserves, player, move):
        board[move.dest[0], move.dest[1], move.size] = EMPTY
        if move.src is None:
            reserves[player, move.size] += 1
        else:
            board[move.src[0], move.src[1], move.size] = player

    @staticmethod
    def _can_take(player, top_size, reserves, movable):
        for size in range(top_size + 1, NUM_SIZES):
            if reserves[player, size] > 0 or movable[size] > 0:
                return True
        return False

    def evaluate(self, board, reserves, player_to_move):
        """Score all lines, playable threats, forks, stability, and material."""
        owners, sizes = top_view(board)
        movable = {self.max_player: [0] * NUM_SIZES,
                   self.min_player: [0] * NUM_SIZES}
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                owner = int(owners[r, c])
                if owner in movable:
                    movable[owner][int(sizes[r, c])] += 1

        totals = {self.max_player: 0.0, self.min_player: 0.0}
        threats = {self.max_player: 0, self.min_player: 0}
        line_values = (0, 7, 48, 420, self.WIN_SCORE)
        for line in LINES[WIN_LENGTH]:
            if any(owners[r, c] == OBSTACLE for r, c in line):
                continue
            for player in (self.max_player, self.min_player):
                count, stability = 0, 0
                feasible = True
                missing = 0
                for r, c in line:
                    owner, size = int(owners[r, c]), int(sizes[r, c])
                    if owner == player:
                        count += 1
                        stability += size
                    else:
                        missing += 1
                        if not self._can_take(player, size, reserves, movable[player]):
                            feasible = False
                if feasible:
                    value = line_values[count] + stability * (2 + count)
                    if count == WIN_LENGTH - 1 and missing == 1:
                        threats[player] += 1
                        value += 750
                    totals[player] += value
        for player in (self.max_player, self.min_player):
            if threats[player] >= 2:
                totals[player] += 7000
            totals[player] += sum((s + 1) * 3 * movable[player][s]
                                  for s in range(NUM_SIZES))
            totals[player] += sum((s + 1) * int(reserves[player, s])
                                  for s in range(NUM_SIZES))
        score = totals[self.max_player] - 1.12 * totals[self.min_player]
        score += 3 if player_to_move == self.max_player else -3
        return int(score)

    def _order_score(self, board, player, move, tt_move, ply, owners, sizes):
        if move == tt_move:
            return 5_000_000
        score = self.history.get((player, move), 0)
        killers = self.killers.get(ply, ())
        if move in killers:
            score += 150_000 - 1000 * killers.index(move)
        dest_owner = int(owners[move.dest])
        score += 200 * self.cell_weight.get(move.dest, 1) + 30 * move.size
        if dest_owner == 3 - player:
            score += 25_000 + 1000 * int(sizes[move.dest])
        elif dest_owner == player:
            score -= 1200
        if move.src is None:
            score += 400
        else:
            under = EMPTY
            for size in range(move.size - 1, -1, -1):
                value = int(board[move.src[0], move.src[1], size])
                if value != EMPTY:
                    under = value
                    break
            if under == player:
                score += 3500
            elif under == 3 - player:
                score -= 35_000
        return score

    def ordered_moves(self, board, reserves, player, moves, tt_move, ply):
        """Put immediate wins first and revealed losses last."""
        owners, sizes = top_view(board)
        ranked = []
        for move in moves:
            self._check_time()
            score = self._order_score(board, player, move, tt_move, ply, owners, sizes)
            self._make(board, reserves, player, move)
            winner = check_winner(board, player)
            self._unmake(board, reserves, player, move)
            if winner == player:
                score += 10_000_000
            elif winner == 3 - player:
                score -= 10_000_000
            ranked.append((score, move))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in ranked]

    def root_candidates(self, board, reserves, player, moves):
        """Return wins, otherwise moves that allow no immediate reply-win.

        This small tactical proof is done before iterative deepening.  It means
        that even a timeout cannot make the agent overlook a one-ply win or
        return a move that loses immediately when a genuine block exists.
        """
        safe = []
        for move in moves:
            self._check_time()
            self._make(board, reserves, player, move)
            winner = check_winner(board, player)
            if winner == player:
                self._unmake(board, reserves, player, move)
                return [move]
            reply_wins = False
            if winner == 0:
                opponent = 3 - player
                for reply in get_valid_moves(board, reserves, opponent):
                    self._check_time()
                    self._make(board, reserves, opponent, reply)
                    reply_wins = check_winner(board, opponent) == opponent
                    self._unmake(board, reserves, opponent, reply)
                    if reply_wins:
                        break
            self._unmake(board, reserves, player, move)
            if not reply_wins and winner == 0:
                safe.append(move)
        return safe if safe else moves

    def _remember_cutoff(self, ply, move, depth, player):
        old = list(self.killers.get(ply, ()))
        if move in old:
            old.remove(move)
        old.insert(0, move)
        self.killers[ply] = tuple(old[:2])
        key = (player, move)
        self.history[key] = self.history.get(key, 0) + depth * depth

    def alphabeta(self, board, reserves, depth, player, alpha, beta, ply):
        self._check_time()
        # Avoid expensive move generation at every leaf.
        if depth <= 0:
            return self.evaluate(board, reserves, player), None

        key = state_key(board, reserves, player)
        original_alpha, original_beta = alpha, beta
        entry = self.tt.get(key)
        tt_move = entry[3] if entry is not None else None
        if entry is not None and entry[0] >= depth:
            _, value, flag, saved_move = entry
            if flag == 0:
                return value, saved_move
            if flag == 1:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value, saved_move

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            if ALLOW_MOVES:
                value = (-self.WIN_SCORE + ply if player == self.max_player
                         else self.WIN_SCORE - ply)
                return value, None
            other = 3 - player
            if not get_valid_moves(board, reserves, other):
                return 0, None
            return self.alphabeta(board, reserves, depth - 1, other,
                                  alpha, beta, ply + 1)

        moves = self.ordered_moves(board, reserves, player, moves, tt_move, ply)
        maximizing = player == self.max_player
        best_value = -self.INF if maximizing else self.INF
        best_move = moves[0]
        for move in moves:
            self._make(board, reserves, player, move)
            winner = check_winner(board, player)
            if winner:
                value = (self.WIN_SCORE - ply if winner == self.max_player
                         else -self.WIN_SCORE + ply)
            else:
                value, _ = self.alphabeta(board, reserves, depth - 1,
                                          3 - player, alpha, beta, ply + 1)
            self._unmake(board, reserves, player, move)
            if maximizing:
                if value > best_value:
                    best_value, best_move = value, move
                alpha = max(alpha, best_value)
            else:
                if value < best_value:
                    best_value, best_move = value, move
                beta = min(beta, best_value)
            if alpha >= beta:
                self._remember_cutoff(ply, move, depth, player)
                break

        flag = 0
        if best_value <= original_alpha:
            flag = 2
        elif best_value >= original_beta:
            flag = 1
        self.tt[key] = (depth, best_value, flag, best_move)
        return best_value, best_move

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        self.max_player, self.min_player = player, opponent
        self.nodes = 0
        self.killers.clear()
        self.history.clear()
        if len(self.tt) > 180_000:
            self.tt.clear()
        # Leave ample room for the current node to unwind and for slower
        # tournament hardware.  Staying legal is stronger than gaining part of
        # one extra depth and receiving a strike.
        self.deadline = start + max(0.05, STEP_TIME_LIMIT - 0.45)

        best_move = moves[0]
        try:
            moves = self.root_candidates(board, reserves, player, moves)
            ordered = self.ordered_moves(board, reserves, player, moves,
                                         self.previous_best, 0)
            best_move = ordered[0]
            self._make(board, reserves, player, best_move)
            immediate = check_winner(board, player) == player
            self._unmake(board, reserves, player, best_move)
            if immediate:
                self.previous_best = best_move
                return best_move
        except SearchTimeout:
            return best_move

        depth, previous_score = 1, 0
        while time.perf_counter() < self.deadline:
            try:
                if depth >= 3:
                    window = 90
                    score, move = self.alphabeta(
                        board, reserves, depth, player,
                        previous_score - window, previous_score + window, 0)
                    if score <= previous_score - window or score >= previous_score + window:
                        score, move = self.alphabeta(
                            board, reserves, depth, player, -self.INF, self.INF, 0)
                else:
                    score, move = self.alphabeta(
                        board, reserves, depth, player, -self.INF, self.INF, 0)
            except SearchTimeout:
                break
            if move is not None:
                best_move, self.previous_best = move, move
                previous_score = score
            if abs(score) >= self.WIN_SCORE - 100:
                break
            depth += 1
        return best_move
