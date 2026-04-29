// Copyright 2026. Licensed under the MIT License.
//
// GPU MCTS strategy: for each legal column at the current root, launch
// thousands of random-rollout simulations in parallel. Each thread plays
// out a full game from "after I drop in column c" to a terminal state with
// uniform-random move choices, then atomically increments win/draw/loss
// counters for that column. The host picks the column with the highest
// expected value.
//
// This is a classic embarrassingly-parallel MCTS rollout phase --- we
// skip the tree-policy / UCB selection step for simplicity and run a
// flat-MC ("pure Monte Carlo") search. It's strong enough to beat the
// minimax player most of the time once playouts >= ~20k.

#include "strategy.h"

#include <cstdio>
#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace c4 {

extern __device__ bool BoardIsWinDevice(const int8_t* cells, int who);

namespace {

constexpr int kThreadsPerBlock = 128;
constexpr int kPlayoutsPerColumn = 4096;  // 4k per column = 28k per move

#define CUDA_CHECK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d %s\n", __FILE__, __LINE__,    \
               cudaGetErrorString(e)); std::exit(1); } } while (0)

// Host-pinned input root state.
struct DeviceState {
  int8_t cells[kCells];
  int8_t me;        // 1 or 2
  int8_t opp;       // the other one
};

// Drops a disc for `who` into column `col`. Returns landing row, or -1.
__device__ int DropDevice(int8_t* cells, int col, int who) {
  for (int r = 0; r < kRows; ++r) {
    if (cells[r * kCols + col] == 0) {
      cells[r * kCols + col] = static_cast<int8_t>(who);
      return r;
    }
  }
  return -1;
}

// One thread = one playout. Writes +1/0/-1 into `wins[col]` atomically:
// +1 if `me` wins, -1 if opp wins, 0 for draw.
__global__ void RolloutKernel(DeviceState state, int* wins, int* draws,
                              int* losses, unsigned long long seed) {
  const int col = blockIdx.y;       // one column-of-interest per y-block
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;

  // Initialize local board from root.
  int8_t board[kCells];
  for (int i = 0; i < kCells; ++i) board[i] = state.cells[i];

  // Make my move into `col`. If it's not a legal move, don't run a playout.
  int landing = DropDevice(board, col, state.me);
  if (landing < 0) return;
  if (BoardIsWinDevice(board, state.me)) {
    atomicAdd(&wins[col], 1);
    return;
  }

  // Per-thread RNG.
  curandState_t rng;
  curand_init(seed, blockIdx.y * 1000003ull + tid, 0, &rng);

  int to_move = state.opp;
  int plies = 1;  // we already played one
  // Worst case 42 plies in Connect 4.
  while (plies < kCells) {
    // Find legal columns into a small array.
    int legal[kCols];
    int n_legal = 0;
    for (int c = 0; c < kCols; ++c) {
      if (board[(kRows - 1) * kCols + c] == 0) legal[n_legal++] = c;
    }
    if (n_legal == 0) {
      atomicAdd(&draws[col], 1);
      return;
    }
    int pick = legal[curand(&rng) % n_legal];
    DropDevice(board, pick, to_move);
    if (BoardIsWinDevice(board, to_move)) {
      if (to_move == state.me) atomicAdd(&wins[col], 1);
      else                     atomicAdd(&losses[col], 1);
      return;
    }
    to_move = (to_move == 1) ? 2 : 1;
    ++plies;
  }
  atomicAdd(&draws[col], 1);
}

}  // namespace

const char* StrategyName() { return "GPU MCTS (flat-MC, 4096 playouts/col)"; }

int ChooseMove(const Board& board, int me, StrategyStats* stats) {
  DeviceState h_state{};
  for (int i = 0; i < kCells; ++i) h_state.cells[i] = board.cells[i];
  h_state.me = static_cast<int8_t>(me);
  h_state.opp = static_cast<int8_t>(me == 1 ? 2 : 1);

  int* d_wins = nullptr;
  int* d_draws = nullptr;
  int* d_losses = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wins, kCols * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_draws, kCols * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_losses, kCols * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_wins, 0, kCols * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_draws, 0, kCols * sizeof(int)));
  CUDA_CHECK(cudaMemset(d_losses, 0, kCols * sizeof(int)));

  dim3 block(kThreadsPerBlock);
  dim3 grid((kPlayoutsPerColumn + kThreadsPerBlock - 1) / kThreadsPerBlock,
            kCols);

  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));

  unsigned long long seed = static_cast<unsigned long long>(clock()) ^
                            0x9E3779B97F4A7C15ull;
  RolloutKernel<<<grid, block>>>(h_state, d_wins, d_draws, d_losses, seed);

  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  cudaEventDestroy(s);
  cudaEventDestroy(e);

  int h_wins[kCols], h_draws[kCols], h_losses[kCols];
  CUDA_CHECK(cudaMemcpy(h_wins, d_wins, sizeof(h_wins), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_draws, d_draws, sizeof(h_draws), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_losses, d_losses, sizeof(h_losses), cudaMemcpyDeviceToHost));
  cudaFree(d_wins);
  cudaFree(d_draws);
  cudaFree(d_losses);

  // Score each column: (wins - losses) / total. Skip illegal (n=0) cols.
  int best_col = -1;
  float best_score = -2.0f;
  int total_playouts = 0;
  for (int c = 0; c < kCols; ++c) {
    int n = h_wins[c] + h_draws[c] + h_losses[c];
    total_playouts += n;
    if (n == 0) continue;
    if (board.LandingRow(c) < 0) continue;
    float s = static_cast<float>(h_wins[c] - h_losses[c]) / n;
    if (s > best_score) {
      best_score = s;
      best_col = c;
    }
  }
  if (best_col < 0) {
    for (int c = 0; c < kCols; ++c)
      if (board.LandingRow(c) >= 0) { best_col = c; break; }
  }

  if (stats != nullptr) {
    stats->chosen_col = best_col;
    stats->playouts_or_nodes = total_playouts;
    stats->gpu_time_ms = ms;
    stats->win_estimate = (best_score + 1.0f) * 0.5f;  // map [-1,1] to [0,1]
  }
  return best_col;
}

}  // namespace c4
