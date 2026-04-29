// Copyright 2026. Licensed under the MIT License.

#include "board.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

namespace c4 {

void Board::Reset() {
  std::memset(cells, 0, sizeof(cells));
  turn = 1;
  status = kOngoing;
  move_count = 0;
}

int Board::LandingRow(int col) const {
  if (col < 0 || col >= kCols) return -1;
  for (int r = 0; r < kRows; ++r) {
    if (cells[r * kCols + col] == 0) return r;
  }
  return -1;
}

#ifndef __CUDA_ARCH__
// We provide the host implementation here. The device version is in
// board_device.cu so it can be marked __device__ in a translation unit
// compiled by nvcc. Both share the same algorithm via the macro below.
#define C4_AT(c, r, k) ((c)[(r)*kCols + (k)])
bool BoardIsWin(const int8_t* cells, int who) {
  // Horizontal.
  for (int r = 0; r < kRows; ++r) {
    int run = 0;
    for (int c = 0; c < kCols; ++c) {
      run = (C4_AT(cells, r, c) == who) ? run + 1 : 0;
      if (run >= kInARow) return true;
    }
  }
  // Vertical.
  for (int c = 0; c < kCols; ++c) {
    int run = 0;
    for (int r = 0; r < kRows; ++r) {
      run = (C4_AT(cells, r, c) == who) ? run + 1 : 0;
      if (run >= kInARow) return true;
    }
  }
  // Diagonal up-right.
  for (int r = 0; r <= kRows - kInARow; ++r) {
    for (int c = 0; c <= kCols - kInARow; ++c) {
      bool all = true;
      for (int k = 0; k < kInARow; ++k) {
        if (C4_AT(cells, r + k, c + k) != who) { all = false; break; }
      }
      if (all) return true;
    }
  }
  // Diagonal up-left.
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
#endif  // __CUDA_ARCH__

bool Board::DropMove(int col) {
  if (status != kOngoing) return false;
  int r = LandingRow(col);
  if (r < 0) return false;
  cells[r * kCols + col] = turn;
  ++move_count;
  if (BoardIsWin(cells, turn)) {
    status = (turn == 1) ? kP1Won : kP2Won;
  } else if (move_count >= kCells) {
    status = kDraw;
  } else {
    turn = (turn == 1) ? 2 : 1;
  }
  return true;
}

std::string Board::ToAscii() const {
  std::ostringstream os;
  for (int r = kRows - 1; r >= 0; --r) {
    os << "| ";
    for (int c = 0; c < kCols; ++c) {
      int v = cells[r * kCols + c];
      char ch = (v == 1) ? 'X' : (v == 2) ? 'O' : '.';
      os << ch << ' ';
    }
    os << "|\n";
  }
  os << "+ ";
  for (int c = 0; c < kCols; ++c) os << c << ' ';
  os << "+\n";
  return os.str();
}

namespace {
const char* StatusName(int8_t s) {
  switch (s) {
    case kOngoing: return "ongoing";
    case kP1Won:   return "p1_won";
    case kP2Won:   return "p2_won";
    case kDraw:    return "draw";
    default:       return "unknown";
  }
}
int8_t ParseStatus(const std::string& s) {
  if (s == "p1_won") return kP1Won;
  if (s == "p2_won") return kP2Won;
  if (s == "draw")   return kDraw;
  return kOngoing;
}
}  // namespace

bool SaveBoardToFile(const std::string& path, const Board& b) {
  std::ofstream o(path);
  if (!o.is_open()) return false;
  o << "TURN " << static_cast<int>(b.turn) << "\n";
  o << "MOVES " << b.move_count << "\n";
  for (int r = kRows - 1; r >= 0; --r) {
    for (int c = 0; c < kCols; ++c) {
      int v = b.cells[r * kCols + c];
      o << (v == 1 ? 'X' : v == 2 ? 'O' : '.');
    }
    o << "\n";
  }
  o << "STATUS " << StatusName(b.status) << "\n";
  return o.good();
}

bool LoadBoardFromFile(const std::string& path, Board* out) {
  std::ifstream in(path);
  if (!in.is_open()) return false;
  out->Reset();
  std::string tag;
  int turn = 1, moves = 0;
  in >> tag >> turn;
  in >> tag >> moves;
  in.ignore();  // consume newline
  for (int r = kRows - 1; r >= 0; --r) {
    std::string row;
    if (!std::getline(in, row)) return false;
    if (static_cast<int>(row.size()) < kCols) return false;
    for (int c = 0; c < kCols; ++c) {
      char ch = row[c];
      out->cells[r * kCols + c] = (ch == 'X') ? 1 : (ch == 'O') ? 2 : 0;
    }
  }
  std::string status_tag, status_val;
  in >> status_tag >> status_val;
  out->turn = static_cast<int8_t>(turn);
  out->move_count = static_cast<int16_t>(moves);
  out->status = ParseStatus(status_val);
  return true;
}

}  // namespace c4
