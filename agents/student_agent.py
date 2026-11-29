"""Student agent: edit ONLY this file."""
# last commit test - Amanda 
from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, check_winner, top_view, LINES
from constants import *
import numpy as np
import time


class SearchTimeout(Exception):
    """Raised when the search reaches its time deadline."""
    pass

@register_agent("student_agent")
class StudentAgent2(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""

        self.WIN_SCORE = 1_000_000
        # instead of maxing out the timer at 2 seconds => do 1.50 seconds of searchtime instead 
        self.SAFETY_MARGIN = 0.50
        super().__init__()
        #current initiated fields 
        self.name = "StudentAgent2"
        self.deadline = 0.0
        self.max_player = PLAYER_1
        self.min_player = PLAYER_2
        # best path from previous ids depth
        self.old_path = []
        # Aspiration half-width relative to the previous depth's score
        self.ASPIRATION_WINDOW = 500

        # weights of the extra heuristics (used in heuristic_evaluation)
        # each line that is ONE piece away from a win
        self.W_THREATS_1 = 200
        # each line that is TWO pieces away from a win
        self.W_THREATS_2 = 20
        # each enemy piece trapped under one of our pieces
        self.W_CAPTURE = 25
        # lines that do not go through the obstacle (found once per turn in step())
        self.open_lines = None
        # bonus per Large piece on top inside a line the opponent has not blocked with their own Large
        self.W_LARGE = 5


    #HEURISTIC 1
    #Helper function to estimate / assign h(n) to all the possible ways that I can win vs my opponent ( + difference )
    def available_pieces(self, reserves, owners, sizes):
        """Reserve and movable top-piece counts by player and size"""
        pieces = {player: [int(count) for count in reserves[player]]
                  for player in (self.max_player, self.min_player)}
        if ALLOW_MOVES:
            for row in range(BOARD_SIZE):
                for col in range(BOARD_SIZE):
                    owner = owners[row][col]
                    if owner in pieces:
                        pieces[owner][sizes[row][col]] += 1
        return pieces

    def estimate_distance(self, line, player, owners, sizes, piece_counts):
        """Estimated moves to complete a line using distinct pieces"""
        available = piece_counts[player].copy()
        missing_sizes = []
        for row, col in line:
            owner = owners[row][col]
            size = sizes[row][col]
            if owner == player:
                # Exclusion of pieces already holding the line
                if ALLOW_MOVES:
                    available[size] -= 1
            else:
                missing_sizes.append(size + 1)

        for minimum_size in missing_sizes:
            # Smallest fitting piece, used once per line
            for size in range(minimum_size, NUM_SIZES):
                if available[size] > 0:
                    available[size] -= 1
                    break
            else:
                return float("inf")
        return len(missing_sizes)

    def distance_to_win(self, board, reserves, line_dists=None):
        """estimate progress toward a winning line using h(n).
        line_dists: optional (my_dists, opp_dists) already computed by line_distances(),
        so the lines are not examined twice for the same position."""
        infinity = float("inf")
        if line_dists is None:
            owners, sizes = top_view(board)
            line_dists = self.line_distances(reserves, owners.tolist(), sizes.tolist())
        my_dist = min(line_dists[0], default=infinity)
        opp_dist = min(line_dists[1], default=infinity)

        def h_n(distance):
            # h(n): a smaller distance receives a larger heuristic score.
            if distance == 0:
                return self.WIN_SCORE
            if distance == infinity:
                return 0
            return 10 ** (WIN_LENGTH - distance)

        my_score = h_n(my_dist)
        opp_score = h_n(opp_dist)

        return my_score - opp_score


    def line_distances(self, reserves, owners, sizes):
        """h(n) of EVERY usable line for both players (not just the best one).
        Shared input for distance and threat scoring"""
        my_dists = []
        opp_dists = []
        piece_counts = self.available_pieces(reserves, owners, sizes)
        # open lines are found once per turn in step(); fall back to all lines if not set
        lines = self.open_lines if self.open_lines is not None else LINES[WIN_LENGTH]
        for line in lines:
            # Lines containing the obstacle cannot be winning lines.
            if any(owners[row][col] == OBSTACLE for row, col in line):
                continue
            my_dists.append(self.estimate_distance(line, self.max_player, owners, sizes, piece_counts))
            opp_dists.append(self.estimate_distance(line, self.min_player, owners, sizes, piece_counts))
        return my_dists, opp_dists

    #HEURISTIC 2
    def threat_count(self, my_dists, opp_dists):
        """reward having SEVERAL lines close to a win.
        distance_to_win only looks at the single best line, but the opponent can block only one
        cell per turn, so two lines that each need one more piece (a "fork") are much stronger."""
        my_one = my_dists.count(1)
        opp_one = opp_dists.count(1)
        my_two = my_dists.count(2)
        opp_two = opp_dists.count(2)
        return (self.W_THREATS_1 * (my_one - opp_one)
                + self.W_THREATS_2 * (my_two - opp_two))

    #HEURISTIC 3
    def captured_pieces(self, stacks, owners, sizes):
        """reward trapping enemy pieces.
        An enemy piece under one of our pieces does not count for any line and cannot move
        until we lift our piece.
        stacks = board.tolist(); owners, sizes = the top view as lists."""
        my_captures = 0
        opp_captures = 0
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                top_owner = owners[row][col]
                if top_owner != self.max_player and top_owner != self.min_player:
                    continue
                # every slot below the top piece
                for size in range(sizes[row][col]):
                    under = stacks[row][col][size]
                    if under != EMPTY and under != top_owner:
                        if top_owner == self.max_player:
                            my_captures += 1
                        else:
                            opp_captures += 1
        return self.W_CAPTURE * (my_captures - opp_captures)


    def heuristic_evaluation(self, board, reserves):
        """Combine the three heuristic scores."""
        # SPEED: compute the top view ONCE and share it with every heuristic.
        # plain Python lists are much faster to index one cell at a time than numpy arrays.
        owners_np, sizes_np = top_view(board)
        owners = owners_np.tolist()
        sizes = sizes_np.tolist()
        reserve_counts = reserves.tolist()

        # Shared distances for progress and threats
        my_dists, opp_dists = self.line_distances(reserve_counts, owners, sizes)

        distance_score = self.distance_to_win(board, reserves, (my_dists, opp_dists))
        threat_score = self.threat_count(my_dists, opp_dists)
        capture_score = self.captured_pieces(board.tolist(), owners, sizes)

        large_score = self.large_piece_bonus(owners, sizes)

        # Immediate wins handled in minimax
        return distance_score + threat_score + capture_score + large_score

    #HEURISTIC 4
    def large_piece_bonus(self, owners, sizes):
        """A Large piece on top can never be covered, so it is a permanent part of its line.
        Count our Large pieces minus the opponent's, only in lines not blocked by an enemy Large."""
        top = NUM_SIZES - 1
        lines = self.open_lines if self.open_lines is not None else LINES[WIN_LENGTH]
        mine = 0
        theirs = 0
        for line in lines:
            my_large = 0
            opp_large = 0
            for row, col in line:
                if sizes[row][col] == top:
                    if owners[row][col] == self.max_player:
                        my_large += 1
                    elif owners[row][col] == self.min_player:
                        opp_large += 1
            if opp_large == 0:
                mine += my_large
            if my_large == 0:
                theirs += opp_large
        return self.W_LARGE * (mine - theirs)

    @staticmethod
    def _make(board, reserves, player, move):
        """In-place legal move with covered pieces unchanged"""
        if move.src is None:
            reserves[player, move.size] -= 1
        else:
            src_row, src_col = move.src
            board[src_row, src_col, move.size] = EMPTY
        dest_row, dest_col = move.dest
        board[dest_row, dest_col, move.size] = player

    @staticmethod
    def _unmake(board, reserves, player, move):
        """Restoration of board slots or reserve count"""
        dest_row, dest_col = move.dest
        board[dest_row, dest_col, move.size] = EMPTY
        if move.src is None:
            reserves[player, move.size] += 1
        else:
            src_row, src_col = move.src
            board[src_row, src_col, move.size] = player

    # win/loss scores now include +depth so the agent prefers the
    # fastest win and the slowest loss (depth = remaining search depth)
    def can_win_now(self, board, reserves, player):
        """WIN CHECK: return a move that makes `player` win immediately, or None.

        One move makes only ONE new cell ours (the destination; the cell a piece is lifted
        from can only lose ownership). So a win is only possible on a line where we already
        have our piece on top of every cell except one: the "missing" cell.
        """
        owners_np, sizes_np = top_view(board)
        owners = owners_np.tolist()
        sizes = sizes_np.tolist()
        lines = self.open_lines if self.open_lines is not None else LINES[WIN_LENGTH]
        # missing cells already checked (two lines can share the same missing cell)
        checked = set()

        for line in lines:
            # count our top pieces in the line and remember the cell that is not ours
            ours = 0
            missing = None
            for row, col in line:
                if owners[row][col] == player:
                    ours += 1
                else:
                    missing = (row, col)
            if ours != WIN_LENGTH - 1 or missing in checked:
                continue
            checked.add(missing)
            row, col = missing
            if owners[row][col] == OBSTACLE:
                continue
            top_size = sizes[row][col]          # -1 if the cell is empty

            # 1) place a reserve piece that fits on the missing cell.
            #    A placement never lifts anything, so it can never uncover an opponent line.
            for size in range(top_size + 1, NUM_SIZES):
                if reserves[player][size] > 0:
                    return Move(None, missing, size)

            # 2) move one of our top pieces from the board onto the missing cell.
            #    Risk of an exposed opponent line or a broken friendly line
            if not ALLOW_MOVES:
                continue
            for src_row in range(BOARD_SIZE):
                for src_col in range(BOARD_SIZE):
                    if owners[src_row][src_col] != player or (src_row, src_col) == missing:
                        continue
                    size = sizes[src_row][src_col]
                    if size <= top_size:
                        continue                # too small to cover the missing cell
                    move = Move((src_row, src_col), missing, size)
                    self._make(board, reserves, player, move)
                    try:
                        if check_winner(board, player) == player:
                            return move
                    finally:
                        self._unmake(board, reserves, player, move)
        return None

    def order_moves(self, board, moves, first_move, current_player):
        """Previous best move, likely blocks, then open-line count"""
        owners, _ = top_view(board)
        owners = owners.tolist()
        opponent = self.min_player if current_player == self.max_player else self.max_player
        open_lines = self.open_lines if self.open_lines is not None else LINES[WIN_LENGTH]
        lines_through_square = {}
        threats_through_square = {}

        for line in open_lines:
            line_owners = [owners[row][col] for row, col in line]
            if OBSTACLE in line_owners:
                continue
            opponent_threat = line_owners.count(opponent) == WIN_LENGTH - 1
            for square, owner in zip(line, line_owners):
                lines_through_square[square] = lines_through_square.get(square, 0) + 1
                # Opponent piece to cover or gap to fill
                if opponent_threat and owner != current_player:
                    threats_through_square[square] = threats_through_square.get(square, 0) + 1

        def priority(move):
            return (
                move == first_move,
                threats_through_square.get(move.dest, 0),
                lines_through_square.get(move.dest, 0),
            )

        return sorted(moves, key=priority, reverse=True)



    def minimax(
        self,
        board,
        reserves,
        depth,
        maximizing_player,
        alpha,
        beta,
        old_path,
        level,
        on_path
    ):
        """
        Depth-limited Minimax with Alpha-Beta Pruning.
        Based on the Minimax implementation from:
        McIlhargey, J. Isolation Adversarial Search Agent. GitHub. https://github.com/jmcilhargey/isolation-adversarial-search-agent
       
        """
        #Stop immediately when the SHARED (from step ()) search deadline is reached.
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

        #establish the max player and min player 
        if maximizing_player:
            current_player = self.max_player
        else:
            current_player = self.min_player

        # WIN CHECK EVERYWHERE: if the player to move can win right now, the position is
        # decided => no need to generate moves, search deeper, or use the heuristic.
        winning_move = self.can_win_now(board, reserves, current_player)
        if winning_move is not None:
            if maximizing_player:
                return self.WIN_SCORE + depth, winning_move, [winning_move] # +depth = faster win scores higher
            return -(self.WIN_SCORE + depth), winning_move, [winning_move] # slower loss scores higher

        possible_moves = get_valid_moves(board,reserves,current_player)

        # a player with no legal moves loses immediately.
        if not possible_moves:
            return (
                -(self.WIN_SCORE + depth) if maximizing_player else self.WIN_SCORE + depth,                
                None,
                []
            )
        #When its time to evaluate the leaves.
        ##evaluate the position at the depth limit.
        if depth <= 0:
            # many leaves ==> must compare based on heuristics 
            position_score = self.heuristic_evaluation(board, reserves)
            return position_score, None, []

        # matching move from previous best path
        first_move = None
        if on_path and level < len(old_path):
            first_move = old_path[level]

        ordered_moves = self.order_moves(board, possible_moves, first_move, current_player)


        #BEST MOVE - Decision making 
        #start with no move selected 
        best_move = None
        best_path = []
        #best_score starts at negative infinity so the first evaluated move will always be better.
        if maximizing_player:
            best_score = float("-inf")
            #one child at a time
            for move in ordered_moves:
                if time.perf_counter() >= self.deadline:
                    raise SearchTimeout

                child_on_path = on_path and move == first_move
                self._make(board, reserves, current_player, move)
                try:
                    winner = check_winner(board, current_player)
                    if winner == self.max_player:
                        return self.WIN_SCORE + depth, move, [move]
                    if winner == self.min_player:
                        score = -(self.WIN_SCORE + depth)
                        child_path = []
                    else:
                        score, _, child_path = self.minimax(
                            board,
                            reserves,
                            depth - 1,
                            False,
                            alpha,
                            beta,
                            old_path,
                            level + 1,
                            child_on_path
                        )
                finally:
                    self._unmake(board, reserves, current_player, move)
                #MAX Keeps move with the highest score 
                if score > best_score:
                    best_score = score
                    best_move = move
                    best_path = [move] + child_path

                #update MAX lower bound
                alpha = max(alpha, best_score)
                #alpha-beta cutoff
                if alpha >= beta:
                    break

        else:
            #MIN wants minimizing score 
            best_score = float("inf")

            #one child at a time
            for move in ordered_moves:
                if time.perf_counter() >= self.deadline:
                    raise SearchTimeout

                child_on_path = on_path and move == first_move
                self._make(board, reserves, current_player, move)
                try:
                    winner = check_winner(board, current_player)
                    if winner == self.min_player:
                        return -(self.WIN_SCORE + depth), move, [move]
                    if winner == self.max_player:
                        score = self.WIN_SCORE + depth
                        child_path = []
                    else:
                        score, _, child_path = self.minimax(
                            board,
                            reserves,
                            depth - 1,
                            True,
                            alpha,
                            beta,
                            old_path,
                            level + 1,
                            child_on_path
                        )
                finally:
                    self._unmake(board, reserves, current_player, move)
                #MIN retain lowest score 
                if score < best_score:
                    best_score = score
                    best_move = move
                    best_path = [move] + child_path

                #update MIN upper bound
                beta = min(beta, best_score)
                #alpha-beta cutoff
                if alpha >= beta:
                    break
        # best score move and path
        return best_score, best_move, best_path

        




    """

    search_Algo(board, reserves, depth){
    Try each legal move for player
    Execute the move on copies of the state
    Search the opponent’s best response using minimax
    Return the best move AND the highest score
    }

    """


    def search_Algo(self, board, reserves, depth, lower_bound, upper_bound):
        """Run one complete depth-limited Minimax search."""

        best_score, best_move, best_path = self.minimax(
            board,
            reserves,
            depth,
            maximizing_player=True,
            alpha=lower_bound,
            beta=upper_bound,
            old_path=self.old_path,
            level=0,
            on_path=True

        )

        # move score and best path
        return best_move, best_score, best_path



    def step(self, board, re    def step(self, board, reserves, player, opponent):
        """Safety net (Imane): any unexpected error returns a legal move instead of costing a strike."""
        try:
            return self._search_step(board, reserves, player, opponent)
        except Exception:
            legal_moves = get_valid_moves(board, reserves, player)
            return legal_moves[0] if legal_moves else None

    def _search_step(self, board, reserves, player, opponent):
        """Return the best move from the last completed threshold iteration."""serves, player, opponent):

        #start timing immediately so move generation is included in step time.
        start = time.perf_counter()

        #check whether there are any legal moves.
        legal_moves = get_valid_moves(board, reserves, player)
        if not legal_moves:
            return None

        #use the first legal move as a safe fallback.
        best_move = legal_moves[0]

        #store which player maximizes and which player minimizes the score.
        self.max_player = player
        self.min_player = opponent
        # no previous path before first ids search
        self.old_path = []

        # the obstacle never moves => find the lines that avoid it once per turn
        # (saves checking every line for the obstacle at every leaf)
        owners, _ = top_view(board)
        self.open_lines = [
            line for line in LINES[WIN_LENGTH]
            if all(owners[row, col] != OBSTACLE for row, col in line)
        ]

        #set the deadline => leaving a safety margin before the time limit.
        search_time = STEP_TIME_LIMIT - self.SAFETY_MARGIN
        self.deadline = start + search_time

        # IDS starts with a Minimax search depth of one.
        depth = 1
        # Score from the last completed depth
        previous_score = None

        #repeat Minimax at increasing depths until time runs out.
        while (time.perf_counter() - start) < search_time:
            try:
                # Full window for depths 1 and 2
                lower_bound = float("-inf")
                upper_bound = float("inf")

                # Narrow window around the previous score from depth 3 onward
                if depth >= 3 and previous_score is not None:
                    lower_bound = previous_score - self.ASPIRATION_WINDOW
                    upper_bound = previous_score + self.ASPIRATION_WINDOW

                new_bestMove, new_bestScore, new_bestPath = self.search_Algo(
                    board, reserves, depth, lower_bound, upper_bound
                )

                # Full-window retry after a fail-low or fail-high
                aspiration_failed = (
                    new_bestScore <= lower_bound
                    or new_bestScore >= upper_bound
                )
                if aspiration_failed:
                    new_bestMove, new_bestScore, new_bestPath = self.search_Algo(
                        board,
                        reserves,
                        depth,
                        float("-inf"),
                        float("inf")
                    )
            except SearchTimeout:
                break

            #save only a fully completed search iteration.
            if new_bestMove is not None:
                best_move = new_bestMove
                previous_score = new_bestScore
                # best path for next ids depth
                self.old_path = new_bestPath

            #no deeper search is needed after finding a forced win.
            if new_bestScore >= self.WIN_SCORE:
                break

            depth += 1

        #return the best move from last completed iteration.
        return best_move
