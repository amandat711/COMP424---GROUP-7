"""Student agent: edit ONLY this file."""
# last commit test - Amanda 
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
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
        # instead of maxing out the timer at 2 seconds => do 1.70 seconds of searchtime instead 
        self.SAFETY_MARGIN = 0.30
        super().__init__()
        #current initiated fields 
        self.name = "StudentAgent"
        self.deadline = 0.0
        self.max_player = PLAYER_1
        self.min_player = PLAYER_2

    def step(self, board, reserves, player, opponent):
        """Return the best move from the last completed threshold iteration."""

        # Start timing immediately so move generation is included in step time.
        start = time.perf_counter()

        # Check whether there are any legal moves.
        legal_moves = get_valid_moves(board, reserves, player)
        if not legal_moves:
            return None

        # Use the first legal move as a safe fallback.
        best_move = legal_moves[0]

        # Store which player maximizes and which player minimizes the score.
        self.max_player = player
        self.min_player = opponent

        # Set the deadline, leaving a safety margin before the time limit.
        search_time = STEP_TIME_LIMIT - self.SAFETY_MARGIN
        self.deadline = start + search_time

        # IDS starts with a Minimax search depth of one.
        depth = 1

        # Repeat Minimax at increasing depths until time runs out.
        while (time.perf_counter() - start) < search_time:
            try:
                new_bestMove, new_bestScore = self.search_Algo(
                    board, reserves, depth
                )
            except SearchTimeout:
                break

            # Save only a fully completed search iteration.
            if new_bestMove is not None:
                best_move = new_bestMove

            # No deeper search is needed after finding a forced win.
            if new_bestScore >= self.WIN_SCORE:
                break

            depth += 1

        # Return the best move from the last completed iteration.
        return best_move
