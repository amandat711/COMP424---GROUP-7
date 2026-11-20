"""Student agent: edit ONLY this file."""
# last commit test - Amanda 
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


class SearchTimeout(Exception):
    """Raised when the search reaches its time deadline."""
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""

        self.WIN_SCORE = 1_000_000
        # instead of maxing out the timer at 2 seconds => do 1.50 seconds of searchtime instead 
        self.SAFETY_MARGIN = 0.50
        super().__init__()
        #current initiated fields 
        self.name = "StudentAgent"
        self.deadline = 0.0
        self.max_player = PLAYER_1
        self.min_player = PLAYER_2
        # best path from previous ids depth
        self.old_path = []


    #HEURISTIC 1
    #Helper function to estimate / assign h(n) to all the possible ways that I can win vs my opponent ( + difference )
    def estimate_distance(self, line, player, reserves, owners, sizes):

        distance = 0
        infinity = float("inf")

        # reserve piece counts
        available_pieces = [
            int(reserves[player, size])
            for size in range(NUM_SIZES)
        ]

        # each cell in the line
        # visible owner and size
        for row, col in line:
            owner = owners[row, col]
            top_size = sizes[row, col]

            if owner == OBSTACLE:
                return infinity
            # cell already owned
            if owner == player:
                continue

            # empty cell
            if owner == EMPTY:
                piece_to_use = None

                # smallest reserve piece
                for size in range(NUM_SIZES):
                    if available_pieces[size] > 0:
                        piece_to_use = size
                        break

                if piece_to_use is None:
                    return infinity

                # use the piece


                available_pieces[piece_to_use] -= 1
                # one move needed
                distance += 1

            # opponent cell
            else:
                piece_to_use = None
                # smallest larger reserve piece
                for size in range(top_size + 1, NUM_SIZES):
                    if available_pieces[size] > 0:
                        piece_to_use = size
                        break
                # no piece can cover the opponent
                if piece_to_use is None:
                    return infinity
                # use the piece
                available_pieces[piece_to_use] -= 1
                # one move needed
                distance += 1

        # moves needed to complete the line
        return distance

    def distance_to_win(self, board, reserves):
        """Estimate progress toward a winning line using h(n)."""
        # estimate my distance from the win - h(n)
        # check for each line (skip lines that have the obstacle) how many moves I am from winning
        # for each position of each line count how many positions do I occupy
        # if the position is occupied by the opponent => check if small or medium then consider a position else if large the line is not good
        # all the distances for all usable lines in array  => min (array_distances) = best h(n)
        # distance = 0 => WIN_SCORE (BEST)

        # do the same for the opponent
        # Subtract to see if the heuristic favors me or my opponent.
        owners, sizes = top_view(board)
        infinity = float("inf")
        # at this point we have not examined anything and the distance for both is the largest (worst case)
        my_dist = infinity
        opp_dist = infinity

        for line in LINES[WIN_LENGTH]:
            # Lines containing the obstacle cannot be winning lines.
            if any(owners[row, col] == OBSTACLE for row, col in line):
                continue
            #my estimated distance from the win
            my_est_dist = self.estimate_distance(line, self.max_player, reserves, owners, sizes)
            # opponent's estimate distance from the win 
            opp_est_dist = self.estimate_distance(line, self.min_player, reserves, owners, sizes)
            # update the distance ( min )
            my_dist = min(my_dist, my_est_dist)
            opp_dist = min(opp_dist, opp_est_dist)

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


    def heuristic_evaluation(self, board, reserves, player_to_move):
        """Combine the three heuristic scores."""
        #get call all heuristics functions and sum them up
        distance_score = self.distance_to_win(board, reserves)

        #ADD HEURISTIC SCORE TOGETHER 
        #opponent_score = self.opponent_immediate_win(
        #    board, reserves, player_to_move
        #)
        #return distance_score + opponent_score
        return distance_score 

    def order_moves(self, moves, first_move):
        """previous best-path move first"""
        # previous best-path move first
        if first_move in moves:
            return [first_move] + [
                move for move in moves
                if move != first_move
            ]

        # original move order
        return moves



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

        possible_moves = get_valid_moves(board,reserves,current_player)

        # a player with no legal moves loses immediately.
        if not possible_moves:
            return (
                -self.WIN_SCORE if maximizing_player else self.WIN_SCORE,
                None,
                []
            )
        #When its time to evaluate the leaves.
        ##evaluate the position at the depth limit.
        if depth <= 0:
            # many leaves ==> must compare based on heuristics 
            position_score = self.heuristic_evaluation(board, reserves, current_player)
            return position_score, None, []

        # matching move from previous best path
        first_move = None
        if on_path and level < len(old_path):
            first_move = old_path[level]

        ordered_moves = self.order_moves(possible_moves, first_move)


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

                #child state only when needed
                new_board, new_reserves = copy_state(board, reserves)
                execute_move(
                    new_board,
                    new_reserves,
                    current_player,
                    move
                )
                winner = check_winner(new_board, current_player)

                # old path valid only along matching moves
                child_on_path = on_path and move == first_move

                #best possible max result
                if winner == self.max_player:
                    return self.WIN_SCORE, move, [move]

                #check both players 
                #+WIN_SCORE if MAX wins.
                #-WIN_SCORE if MIN wins.
                if winner == self.min_player:
                    score = -self.WIN_SCORE
                    child_path = []



                #if nobody won 
                else:
                    score, _, child_path = self.minimax(
                        new_board,
                        new_reserves,
                        depth - 1,
                        False,
                        alpha,
                        beta,
                        old_path,
                        level + 1,
                        child_on_path
                    )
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

                #child state only when needed
                new_board, new_reserves = copy_state(board, reserves)
                execute_move(
                    new_board,
                    new_reserves,
                    current_player,
                    move
                )
                winner = check_winner(new_board, current_player)

                # old path valid only along matching moves
                child_on_path = on_path and move == first_move

                #best possible min result
                if winner == self.min_player:
                    return -self.WIN_SCORE, move, [move]

                if winner == self.max_player:
                    score = self.WIN_SCORE
                    child_path = []
                else:
                    score, _, child_path = self.minimax(
                        new_board,
                        new_reserves,
                        depth - 1,
                        True,
                        alpha,
                        beta,
                        old_path,
                        level + 1,
                        child_on_path
                    )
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


    def search_Algo(self, board, reserves, depth):
        """Run one complete depth-limited Minimax search."""

        best_score, best_move, best_path = self.minimax(
            board,
            reserves,
            depth,
            maximizing_player=True,
            alpha=float("-inf"),
            beta=float("inf"),
            old_path=self.old_path,
            level=0,
            on_path=True

        )

        # move score and best path
        return best_move, best_score, best_path



    def step(self, board, reserves, player, opponent):
        """Return the best move from the last completed threshold iteration."""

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

        #set the deadline => leaving a safety margin before the time limit.
        search_time = STEP_TIME_LIMIT - self.SAFETY_MARGIN
        self.deadline = start + search_time

        # IDS starts with a Minimax search depth of one.
        depth = 1

        #repeat Minimax at increasing depths until time runs out.
        while (time.perf_counter() - start) < search_time:
            try:
                new_bestMove, new_bestScore, new_bestPath = self.search_Algo(
                    board, reserves, depth
                )
            except SearchTimeout:
                break

            #save only a fully completed search iteration.
            if new_bestMove is not None:
                best_move = new_bestMove
                # best path for next ids depth
                self.old_path = new_bestPath

            #no deeper search is needed after finding a forced win.
            if new_bestScore >= self.WIN_SCORE:
                break

            depth += 1

        #return the best move from last completed iteration.
        return best_move
