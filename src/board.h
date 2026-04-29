// Copyright 2026. Licensed under the MIT License.
//
// Connect 4 board representation, shared between host and device.
//
// Layout: 6 rows x 7 cols, stored row-major in `cells[ROWS*COLS]`.
// cells[r*COLS + c] is 0 (empty), 1 (player 1, red), or 2 (player 2, yellow).
// Row 0 is the BOTTOM of the board (gravity pulls discs to row 0).
//
// The board on disk is a tiny ASCII protocol so two cooperating processes
// can exchange state via a shared file:
//
//   line 1: "TURN <1|2>"          # whose turn it is
//   line 2: "MOVES <count>"       # plies played so far
//   line 3..8: 7 chars per row    # row 5 (top) first, row 0 (bottom) last
//                                 # '.' empty, 'X' p1, 'O' p2
//   line 9: "STATUS <ongoing|p1_won|p2_won|draw>"
//
// Keeping it ASCII makes the lock-file protocol debuggable by eye.

#ifndef CUDA_C4_SRC_BOARD_H_
#define CUDA_C4_SRC_BOARD_H_

#include <cstdint>
#include <string>

namespace c4 {

constexpr int kRows = 6;
constexpr int kCols = 7;
constexpr int kCells = kRows * kCols;
constexpr int kInARow = 4;

enum Status : int8_t {
  kOngoing = 0,
  kP1Won = 1,
  kP2Won = 2,
  kDraw = 3,
};

// Plain-old-data board so it can be memcpy'd to the GPU.
struct Board {
  int8_t cells[kCells];  // 0 empty, 1 p1, 2 p2
  int8_t turn;           // 1 or 2
  int8_t status;         // Status enum
  int16_t move_count;    // plies played

  // Returns the row index that a disc dropped in `col` will land in,
  // or -1 if the column is full.
  int LandingRow(int col) const;

  // Drops a disc for the current `turn` in `col`. Updates status. Returns
  // false if the column is full (illegal).
  bool DropMove(int col);

  // Empty the board into starting state with player 1 to move.
  void Reset();

  // Render to multi-line ASCII (for stdout / log files).
  std::string ToAscii() const;
};

// Determine whether a given hypothetical board state is a win for player
// `who`. Used both on host and inside CUDA kernels.
#ifdef __CUDACC__
__host__ __device__
#endif
bool BoardIsWin(const int8_t* cells, int who);

// File-format helpers (host only).
bool LoadBoardFromFile(const std::string& path, Board* out);
bool SaveBoardToFile(const std::string& path, const Board& board);

}  // namespace c4

#endif  // CUDA_C4_SRC_BOARD_H_
