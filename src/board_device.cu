// Copyright 2026. Licensed under the MIT License.
//
// Device implementation of BoardIsWin so it can be called from kernels.

#include "board.h"

namespace c4 {

#define C4_AT(c, r, k) ((c)[(r)*kCols + (k)])

__device__ bool BoardIsWinDevice(const int8_t* cells, int who) {
  for (int r = 0; r < kRows; ++r) {
    int run = 0;
    for (int c = 0; c < kCols; ++c) {
      run = (C4_AT(cells, r, c) == who) ? run + 1 : 0;
      if (run >= kInARow) return true;
    }
  }
  for (int c = 0; c < kCols; ++c) {
    int run = 0;
    for (int r = 0; r < kRows; ++r) {
      run = (C4_AT(cells, r, c) == who) ? run + 1 : 0;
      if (run >= kInARow) return true;
    }
  }
  for (int r = 0; r <= kRows - kInARow; ++r) {
    for (int c = 0; c <= kCols - kInARow; ++c) {
      bool all = true;
      for (int k = 0; k < kInARow; ++k) {
        if (C4_AT(cells, r + k, c + k) != who) { all = false; break; }
      }
      if (all) return true;
    }
  }
  for (int r = 0; r <= kRows - kInARow; ++r) {
    for (int c = kInARow - 1; c < kCols; ++c) {
      bool all = true;
      for (int k = 0; k < kInARow; ++k) {
        if (C4_AT(cells, r + k, c - k) != who) { all = false; break; }
      }
      if (all) return true;
    }
  }
  return false;
}

#undef C4_AT

}  // namespace c4
