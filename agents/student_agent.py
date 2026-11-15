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
        #best move from previous IDS depth
        self.moveOrder = None
        #current IDS depth => root node check
        self.root_depth = 0


    #HEURISTIC 1

    def estimate_distance(self, line, player, reserves, owners, sizes):

        distance = 0
        infinity = float("inf")

        # available_pieces = copy of player's reserves
        available_pieces = [
            int(reserves[player, size])
            for size in range(NUM_SIZES)
        ]

        # For every position in the line:
        # Get the visible owner and size.
        for row, col in line:
            owner = owners[row, col]
            top_size = sizes[row, col]

            if owner == OBSTACLE:
                return infinity
            # If the player already owns the position, no move is needed.
            if owner == player:
                continue



            # If the position is empty, find an available reserve piece.
            if owner == EMPTY:
                piece_to_use = None

                # Find the smallest available reserve piece.
                for size in range(NUM_SIZES):
                    if available_pieces[size] > 0:
                        piece_to_use = size
                        break

                if piece_to_use is None:
                    return infinity

                # Use the smallest available piece.
                # Remove it from available_pieces.


                available_pieces[piece_to_use] -= 1
                # Filling the position requires one move.
                distance += 1

            # Otherwise, the position belongs to the opponent.
            else:
                piece_to_use = None
                # Find the smallest available reserve piece
                # that is larger than the opponent's piece.
                for size in range(top_size + 1, NUM_SIZES):
                    if available_pieces[size] > 0:
                        piece_to_use = size
                        break
                # If no larger piece is available, return infinity.
                if piece_to_use is None:
                    return infinity
                # Remove that piece from available_pieces.
                available_pieces[piece_to_use] -= 1
                # One move is needed.
                distance += 1

        # Complete the line in this number of moves.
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


    def opponent_immediate_win(self, board, reserves, player_to_move):
        """evaluate immediate winning threats from the opponent.
            prolong the game last minute """
        # if it is my opponents turn and they are 1 move from winning then heuristics returns -1000 (worse outcome)
        # if I can block my oponent then heuristic returns 0. (my best move for my best outcome)
        # Implement heuristic 2
        return 0


    def uncovering_risk(self, board, reserves):
        """Evaluate the danger of revealing opponent pieces.
        GIVENT HEURISTIC 2 should I consider this ? - its different but pretty similar """
                # Implement heuristic 3
        return 0


    def heuristic_evaluation(self, board, reserves, player_to_move):
        """Combine the three heuristic scores."""
        #get call all heuristics functions and sum them up
        distance_score = self.distance_to_win(board, reserves)

        opponent_score = self.opponent_immediate_win(
            board, reserves, player_to_move
        )

        return distance_score + opponent_score

    def has_immediate_win(self, board, reserves, player):
        """Check for an immediate winning move"""
        #try every legal move for the player
        for move in get_valid_moves(board, reserves, player):
            #timeout check during move ordering
            if time.perf_counter() >= self.deadline:
                raise SearchTimeout

            #execute move on a copied state
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)

            #winning move found
            if check_winner(next_board, player) == player:
                return True

        #no immediate win
        return False

    def order_moves(self, board, reserves, moves, current_player, depth):
        """Tactical + move ordering"""
        #opponent for the current node
        opponent = (
            self.min_player if current_player == self.max_player
            else self.max_player
        )

        #immediate opponent threat before current move
        opponent_threatens_win = self.has_immediate_win(
            board, reserves, opponent
        )

        #stores the best move found during the previous completed search depth
        moveOrder = self.moveOrder if depth == self.root_depth else None
        ordered = []

        #assign priority to every move
        for original_index, move in enumerate(moves):
            #timeout check during ordering
            if time.perf_counter() >= self.deadline:
                raise SearchTimeout

            #copied result state => reused by minimax
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, current_player, move)
            winner = check_winner(next_board, current_player)

            #priority 0 => immediate win
            if winner == current_player:
                priority = 0

            #priority 1 => block every immediate opponent win
            elif (opponent_threatens_win and winner != opponent
                  and not self.has_immediate_win(
                      next_board, next_reserves, opponent
                  )):
                priority = 1

            #priority 2 => previous IDS best move
            elif move == moveOrder:
                priority = 2

            #priority 3 => original move order
            else:
                priority = 3

            #state saved with move => no second execution
            ordered.append((
                priority,
                original_index,
                move,
                next_board,
                next_reserves,
                winner,
            ))

        #priority first => original order for ties
        ordered.sort(key=lambda item: item[:2])
        return [item[2:] for item in ordered]



    def minimax(self, board, reserves, depth, maximizing_player, alpha, beta):
        """
        Depth-limited Minimax with Alpha-Beta Pruning.
        Based on the Minimax implementation from:
        McIlhargey, J. Isolation Adversarial Search Agent. GitHub. https://github.com/jmcilhargey/isolation-adversarial-search-agent
       
        """
        #Stop immediately when the search deadline is reached.
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

        #establish the max player and min player 
        if maximizing_player:
            current_player = self.max_player
        else:
            current_player = self.min_player

        possible_moves = get_valid_moves(board,reserves,current_player)

        #handle a player with no legal moves => player with no legal move loses.
        if not possible_moves:
            if ALLOW_MOVES:
                #having no move is a loss.
                if maximizing_player:
                    return -self.WIN_SCORE, None
                return self.WIN_SCORE, None

            #if it is the maximizing player’s turn, the other player is the minimizing player.
            #if it is the minimizing player’s turn, the other player is the maximizing player.
            other_player = (
                self.min_player if maximizing_player else self.max_player
            )
            #check if that other player has any moves:
            other_moves = get_valid_moves(
                board,
                reserves,
                other_player
            )

            #neither player can move:draw.
            if not other_moves:
                return 0, None

            #current player passes their turn.
            #Algo continues with the other player
            return self.minimax(
                board,
                reserves,
                depth - 1,
                not maximizing_player,
                alpha,
                beta
            )

        ##evaluate the position at the depth limit.
        if depth <= 0:
            position_score = self.heuristic_evaluation(board, reserves, current_player)
            return position_score, None

        ordered_moves = self.order_moves(
            board, reserves, possible_moves, current_player, depth
        )


        #BEST MOVE - Decision making 
        #start with no move selected 
        best_move = None
        #best_score starts at negative infinity so the first evaluated move will always be better.
        if maximizing_player:
            best_score = float("-inf")
            #loop through every legal move and STOP search if timeout 
            for (move, new_board, new_reserves, winner) in ordered_moves:
                if time.perf_counter() >= self.deadline:
                    raise SearchTimeout
                #check both players 
                #+WIN_SCORE if MAX wins.
                #-WIN_SCORE if MIN wins.
                if winner == self.max_player:
                    score = self.WIN_SCORE
                elif winner == self.min_player:
                    score = -self.WIN_SCORE



                #if nobody won 
                else:
                    score, _ = self.minimax(
                        new_board,
                        new_reserves,
                        depth - 1,
                        False,
                        alpha,
                        beta
                    )
                #MAX Keeps move with the highest score 
                if score > best_score:
                    best_score = score
                    best_move = move

                #update MAX lower bound
                alpha = max(alpha, best_score)
                #alpha-beta cutoff
                if alpha >= beta:
                    break

        else:
            #MIN wants minimizing score 
            best_score = float("inf")

            for (move, new_board, new_reserves, winner) in ordered_moves:
                if time.perf_counter() >= self.deadline:
                    raise SearchTimeout

                if winner == self.max_player:
                    score = self.WIN_SCORE
                elif winner == self.min_player:
                    score = -self.WIN_SCORE
                else:
                    score, _ = self.minimax(
                        new_board,
                        new_reserves,
                        depth - 1,
                        True,
                        alpha,
                        beta
                    )
                #MIN retain lowest score 
                if score < best_score:
                    best_score = score
                    best_move = move

                #update MIN upper bound
                beta = min(beta, best_score)
                #alpha-beta cutoff
                if alpha >= beta:
                    break
        #return the best score and best move for step()
        return best_score, best_move

        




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

        #root depth => PV comparison
        self.root_depth = depth
        best_score, best_move = self.minimax(
            board,
            reserves,
            depth,
            maximizing_player=True,
            alpha=float("-inf"),
            beta=float("inf")

        )

        # step() expects the move first and score second.
        return best_move, best_score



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
        #no PV move before first IDS search
        self.moveOrder = None

        #set the deadline => leaving a safety margin before the time limit.
        search_time = STEP_TIME_LIMIT - self.SAFETY_MARGIN
        self.deadline = start + search_time

        # IDS starts with a Minimax search depth of one.
        depth = 1

        #repeat Minimax at increasing depths until time runs out.
        while (time.perf_counter() - start) < search_time:
            try:
                new_bestMove, new_bestScore = self.search_Algo(
                    board, reserves, depth
                )
            except SearchTimeout:
                break

            #save only a fully completed search iteration.
            if new_bestMove is not None:
                best_move = new_bestMove
                #PV move for next IDS depth
                self.moveOrder = new_bestMove

            #no deeper search is needed after finding a forced win.
            if new_bestScore >= self.WIN_SCORE:
                break

            depth += 1

        #return the best move from last completed iteration.
        return best_move
