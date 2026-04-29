// Copyright 2026. Licensed under the MIT License.
//
// GPU minimax strategy: launch 7 blocks (one per top-level column). Each
// block runs an iterative depth-limited alpha-beta search of the subtree
// rooted at "I drop in column c", using a small explicit stack in shared
// memory. The heuristic at the depth horizon counts open 4-in-a-row
// windows weighted by how many of my discs they contain. The host picks
// the column with the highest returned score.
//
// This is a different parallel pattern from the MCTS strategy: instead of
// 28k threads doing random rollouts, we have 7 blocks doing deterministic
// search. The two strategies make moves with very different
// characteristics, which is the point of pitting them against each other.

#include "strategy.h"

#include <climits>
#include <cstdio>
#include <cuda_runtime.h>

namespace c4 {

extern __device__ bool BoardIsWinDevice(const int8_t* cells, int who);

namespace {

constexpr int kMaxDepth = 6;     // plies of search beyond the root move
constexpr int kThreads = 32;     // we use one thread per block; rest idle
constexpr int kInf = 1000000;

#define CUDA_CHECK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d %s\n", __FILE__, __LINE__,    \
               cudaGetErrorString(e)); std::exit(1); } } while (0)

struct DeviceState {
  int8_t cells[kCells];
  int8_t me;
  int8_t opp;
};

__device__ int DropDev(int8_t* cells, int col, int who) {
  for (int r = 0; r < kRows; ++r) {
    if (cells[r * kCols + col] == 0) {
      cells[r * kCols + col] = static_cast<int8_t>(who);
      return r;
    }
  }
  return -1;
}

__device__ void UndoDev(int8_t* cells, int col, int row) {
  cells[row * kCols + col] = 0;
}

// Heuristic: sum over every 4-in-a-row window of f(my, opp) where
//   f = +inf if my == 4, -inf if opp == 4,
//       100 / 10 / 1 if my == 3/2/1 and opp == 0, mirrored for opp.
__device__ int Heuristic(const int8_t* cells, int me, int opp) {
  auto Score = [&](int my_c, int opp_c) -> int {
    if (my_c == 4) return  100000;
    if (opp_c == 4) return -100000;
    if (opp_c == 0) {
      if (my_c == 3) return 100;
      if (my_c == 2) return 10;
      if (my_c == 1) return 1;
    }
    if (my_c == 0) {
      if (opp_c == 3) return -100;
      if (opp_c == 2) return -10;
      if (opp_c == 1) return -1;
    }
    return 0;
  };

  int total = 0;
  // Horizontal.
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c <= kCols - 4; ++c) {
      int my_c = 0, opp_c = 0;
      for (int k = 0; k < 4; ++k) {
        int v = cells[r * kCols + c + k];
        if (v == me) ++my_c;
        else if (v == opp) ++opp_c;
      }
      total += Score(my_c, opp_c);
    }
  }
  // Vertical.
  for (int c = 0; c < kCols; ++c) {
    for (int r = 0; r <= kRows - 4; ++r) {
      int my_c = 0, opp_c = 0;
      for (int k = 0; k < 4; ++k) {
        int v = cells[(r + k) * kCols + c];
        if (v == me) ++my_c;
        else if (v == opp) ++opp_c;
      }
      total += Score(my_c, opp_c);
    }
  }
  // Diagonals.
  for (int r = 0; r <= kRows - 4; ++r) {
    for (int c = 0; c <= kCols - 4; ++c) {
      int my_c = 0, opp_c = 0;
      for (int k = 0; k < 4; ++k) {
        int v = cells[(r + k) * kCols + c + k];
        if (v == me) ++my_c;
        else if (v == opp) ++opp_c;
      }
      total += Score(my_c, opp_c);
    }
  }
  for (int r = 0; r <= kRows - 4; ++r) {
    for (int c = 3; c < kCols; ++c) {
      int my_c = 0, opp_c = 0;
      for (int k = 0; k < 4; ++k) {
        int v = cells[(r + k) * kCols + c - k];
        if (v == me) ++my_c;
        else if (v == opp) ++opp_c;
      }
      total += Score(my_c, opp_c);
    }
  }
  return total;
}

// Recursive alpha-beta. Implemented recursively (the device stack is fine
// for depth=6; 7^6 = 117649 leaves but pruning is aggressive). Counts
// nodes visited via *nodes for stats reporting.
__device__ int AlphaBeta(int8_t* cells, int depth, int alpha, int beta,
                         int to_move, int me, int opp, int* nodes) {
  atomicAdd(nodes, 1);
  // Terminal checks.
  if (BoardIsWinDevice(cells, me)) return  100000 + depth;
  if (BoardIsWinDevice(cells, opp)) return -100000 - depth;
  if (depth == 0) return Heuristic(cells, me, opp);

  // Move ordering: center columns first.
  const int order[kCols] = {3, 2, 4, 1, 5, 0, 6};
  bool any_move = false;
  if (to_move == me) {
    int best = -kInf;
    for (int i = 0; i < kCols; ++i) {
      int c = order[i];
      int r = DropDev(cells, c, me);
      if (r < 0) continue;
      any_move = true;
      int score = AlphaBeta(cells, depth - 1, alpha, beta, opp, me, opp, nodes);
      UndoDev(cells, c, r);
      if (score > best) best = score;
      if (best > alpha) alpha = best;
      if (alpha >= beta) return best;
    }
    return any_move ? best : 0;
  } else {
    int best = kInf;
    for (int i = 0; i < kCols; ++i) {
      int c = order[i];
      int r = DropDev(cells, c, opp);
      if (r < 0) continue;
      any_move = true;
      int score = AlphaBeta(cells, depth - 1, alpha, beta, me, me, opp, nodes);
      UndoDev(cells, c, r);
      if (score < best) best = score;
      if (best < beta) beta = best;
      if (alpha >= beta) return best;
    }
    return any_move ? best : 0;
  }
}

// One block per top-level column. Block does: drop in col, run alpha-beta,
// store score for that column.
__global__ void MinimaxKernel(DeviceState st, int* col_scores,
                              int* col_legal, int* nodes) {
  if (threadIdx.x != 0) return;  // 1 active thread per block
  int col = blockIdx.x;
  int8_t cells[kCells];
  for (int i = 0; i < kCells; ++i) cells[i] = st.cells[i];

  int landed = DropDev(cells, col, st.me);
  if (landed < 0) {
    col_legal[col] = 0;
    col_scores[col] = -kInf;
    return;
  }
  col_legal[col] = 1;
  if (BoardIsWinDevice(cells, st.me)) {
    col_scores[col] = 200000;
    return;
  }
  int score = AlphaBeta(cells, kMaxDepth - 1, -kInf, kInf, st.opp, st.me,
                        st.opp, nodes);
  col_scores[col] = score;
}

}  // namespace

const char* StrategyName() { return "GPU minimax (alpha-beta, depth=6)"; }

int ChooseMove(const Board& board, int me, StrategyStats* stats) {
  DeviceState h_state{};
  for (int i = 0; i < kCells; ++i) h_state.cells[i] = board.cells[i];
  h_state.me = static_cast<int8_t>(me);
  h_state.opp = static_cast<int8_t>(me == 1 ? 2 : 1);

  int* d_scores = nullptr;
  int* d_legal = nullptr;
  int* d_nodes = nullptr;
  CUDA_CHECK(cudaMalloc(&d_scores, kCols * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_legal, kCols * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_nodes, sizeof(int)));
  CUDA_CHECK(cudaMemset(d_nodes, 0, sizeof(int)));

  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(s));

  MinimaxKernel<<<kCols, kThreads>>>(h_state, d_scores, d_legal, d_nodes);

  CUDA_CHECK(cudaEventRecord(e));
  CUDA_CHECK(cudaEventSynchronize(e));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
  cudaEventDestroy(s);
  cudaEventDestroy(e);

  int h_scores[kCols], h_legal[kCols], h_nodes = 0;
  CUDA_CHECK(cudaMemcpy(h_scores, d_scores, sizeof(h_scores), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_legal, d_legal, sizeof(h_legal), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_nodes, d_nodes, sizeof(int), cudaMemcpyDeviceToHost));
  cudaFree(d_scores);
  cudaFree(d_legal);
  cudaFree(d_nodes);

  int best_col = -1;
  int best_score = INT_MIN;
  // Tie-break with center preference.
  const int order[kCols] = {3, 2, 4, 1, 5, 0, 6};
  for (int i = 0; i < kCols; ++i) {
    int c = order[i];
    if (!h_legal[c]) continue;
    if (h_scores[c] > best_score) {
      best_score = h_scores[c];
      best_col = c;
    }
  }
  if (best_col < 0) {
    for (int c = 0; c < kCols; ++c)
      if (board.LandingRow(c) >= 0) { best_col = c; break; }
  }

  if (stats != nullptr) {
    stats->chosen_col = best_col;
    stats->playouts_or_nodes = h_nodes;
    stats->gpu_time_ms = ms;
    // Map score (~ -200000..200000) into [0,1] for logging.
    float sc = static_cast<float>(best_score) / 200000.0f;
    if (sc < -1.0f) sc = -1.0f;
    if (sc > 1.0f) sc = 1.0f;
    stats->win_estimate = (sc + 1.0f) * 0.5f;
  }
  return best_col;
}

}  // namespace c4
