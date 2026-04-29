// Copyright 2026. Licensed under the MIT License.
//
// Player binary. Each side of the match is its own process running this
// program, linked against either mcts_strategy.cu or minimax_strategy.cu.
// Coordination with the opponent is via two files in --game-dir:
//
//   board.txt   shared game state (see board.h for format)
//   .lock       presence-only lock file; whoever creates it owns the turn
//
// Protocol:
//   loop:
//     if board.STATUS != ongoing: exit
//     if board.TURN != me: sleep briefly, retry
//     atomically create .lock (O_EXCL)
//        if fail: another process beat us, retry
//     re-read board (it may have changed)
//     if not my turn or game over: release .lock, retry
//     compute move via ChooseMove
//     mutate board, save back, append to moves.log
//     remove .lock
//
// The (deliberately simple) lock-file design works across processes,
// across hosts on a shared filesystem, and is debuggable by `ls`.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "board.h"
#include "strategy.h"

namespace c4 {

namespace {

struct Args {
  std::string game_dir = "games/run";
  int me = 1;            // 1 or 2
  int max_moves = 60;    // safety cap
  int poll_ms = 50;      // sleep when waiting for turn
};

bool ParseArgs(int argc, char** argv, Args* a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto Next = [&](const char* f) {
      if (i + 1 >= argc) {
        std::cerr << f << " needs a value\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (s == "--game-dir") a->game_dir = Next("--game-dir");
    else if (s == "--me") a->me = std::atoi(Next("--me"));
    else if (s == "--max-moves") a->max_moves = std::atoi(Next("--max-moves"));
    else if (s == "--poll-ms") a->poll_ms = std::atoi(Next("--poll-ms"));
    else if (s == "--help" || s == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " --game-dir <dir> --me <1|2> [--max-moves N] [--poll-ms N]\n";
      std::exit(0);
    } else {
      std::cerr << "Unknown arg: " << s << "\n";
      return false;
    }
  }
  if (a->me != 1 && a->me != 2) {
    std::cerr << "--me must be 1 or 2\n";
    return false;
  }
  return true;
}

bool TryAcquireLock(const std::string& lock_path) {
  int fd = ::open(lock_path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
  if (fd < 0) return false;
  ::close(fd);
  return true;
}

void ReleaseLock(const std::string& lock_path) {
  ::unlink(lock_path.c_str());
}

void Sleep(int ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

void AppendLog(const std::string& path, const std::string& line) {
  std::ofstream o(path, std::ios::app);
  o << line << "\n";
}

}  // namespace

}  // namespace c4

int main(int argc, char** argv) {
  c4::Args args;
  if (!c4::ParseArgs(argc, argv, &args)) return 1;

  // Files we'll touch.
  const std::string board_path = args.game_dir + "/board.txt";
  const std::string lock_path = args.game_dir + "/.lock";
  const std::string log_path = args.game_dir + "/moves.log";

  std::cerr << "[player " << args.me << "] strategy: " << c4::StrategyName()
            << "  game_dir=" << args.game_dir << "\n";

  int my_moves = 0;
  while (my_moves < args.max_moves) {
    // Peek at the board without taking the lock.
    c4::Board peek{};
    if (!c4::LoadBoardFromFile(board_path, &peek)) {
      c4::Sleep(args.poll_ms);
      continue;
    }
    if (peek.status != c4::kOngoing) {
      std::cerr << "[player " << args.me << "] game over (status=" << +peek.status
                << ")\n";
      break;
    }
    if (peek.turn != args.me) {
      c4::Sleep(args.poll_ms);
      continue;
    }
    if (!c4::TryAcquireLock(lock_path)) {
      c4::Sleep(args.poll_ms);
      continue;
    }
    // Re-read under lock.
    c4::Board board{};
    if (!c4::LoadBoardFromFile(board_path, &board) ||
        board.status != c4::kOngoing || board.turn != args.me) {
      c4::ReleaseLock(lock_path);
      c4::Sleep(args.poll_ms);
      continue;
    }

    c4::StrategyStats stats;
    int col = c4::ChooseMove(board, args.me, &stats);
    if (col < 0 || !board.DropMove(col)) {
      std::cerr << "[player " << args.me << "] no legal move; bailing\n";
      c4::ReleaseLock(lock_path);
      break;
    }
    c4::SaveBoardToFile(board_path, board);

    char log[256];
    std::snprintf(log, sizeof(log),
                  "move=%-2d player=%d col=%d strategy='%s' "
                  "metric=%d gpu_ms=%.2f win_est=%.3f status=%d",
                  board.move_count, args.me, col, c4::StrategyName(),
                  stats.playouts_or_nodes, stats.gpu_time_ms,
                  stats.win_estimate, board.status);
    c4::AppendLog(log_path, log);
    std::cerr << "[player " << args.me << "] " << log << "\n";

    c4::ReleaseLock(lock_path);
    ++my_moves;
    if (board.status != c4::kOngoing) break;
  }
  return 0;
}
