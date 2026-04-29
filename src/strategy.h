// Copyright 2026. Licensed under the MIT License.
//
// Strategy interface. Two GPU strategies are provided in their own .cu files:
//   - mcts_strategy.cu  : massively-parallel Monte Carlo Tree Search
//   - minimax_strategy.cu: depth-limited alpha-beta minimax
//
// Each strategy is built into its own binary (player_mcts / player_minimax)
// linked with main_player.cpp. The main loop polls a lock file, picks a
// move via ChooseMove(), writes the new board, and releases the lock.

#ifndef CUDA_C4_SRC_STRATEGY_H_
#define CUDA_C4_SRC_STRATEGY_H_

#include "board.h"

namespace c4 {

struct StrategyStats {
  // Filled in by the strategy. Used for the move log.
  int chosen_col = -1;
  int playouts_or_nodes = 0;   // semantics depend on strategy
  float gpu_time_ms = 0.0f;
  float win_estimate = 0.0f;   // probability/score for chosen move
};

// Returns the column to play, given the current state of the board.
// Caller guarantees `board.status == kOngoing` and there is at least one
// legal move. `me` is 1 or 2, the player to move (== board.turn).
int ChooseMove(const Board& board, int me, StrategyStats* stats);

// Optional human-readable identifier of the strategy.
const char* StrategyName();

}  // namespace c4

#endif  // CUDA_C4_SRC_STRATEGY_H_
