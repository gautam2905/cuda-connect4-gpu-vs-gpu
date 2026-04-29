// Copyright 2026. Licensed under the MIT License.
//
// Arbiter: prepares the game directory, kicks off two player processes,
// and watches the shared board, printing each new state to stdout. The
// arbiter does NOT play -- it only sets up the board, supervises the
// processes, and renders. Each move is decided entirely on the GPU.
//
// Usage:
//   ./bin/arbiter --p1 ./bin/player_mcts --p2 ./bin/player_minimax
//                 --game-dir games/run1 --max-moves 60

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "board.h"

namespace c4 {

namespace {

struct Args {
  std::string p1 = "./bin/player_mcts";
  std::string p2 = "./bin/player_minimax";
  std::string game_dir = "games/run1";
  int max_moves = 60;
  int render_ms = 200;
};

bool Parse(int argc, char** argv, Args* a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto Next = [&](const char* f) {
      if (i + 1 >= argc) {
        std::cerr << f << " needs value\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (s == "--p1") a->p1 = Next("--p1");
    else if (s == "--p2") a->p2 = Next("--p2");
    else if (s == "--game-dir") a->game_dir = Next("--game-dir");
    else if (s == "--max-moves") a->max_moves = std::atoi(Next("--max-moves"));
    else if (s == "--render-ms") a->render_ms = std::atoi(Next("--render-ms"));
    else if (s == "--help" || s == "-h") {
      std::cout
          << "Usage: " << argv[0]
          << " --p1 <bin> --p2 <bin> --game-dir <dir> [--max-moves N]\n";
      std::exit(0);
    } else {
      std::cerr << "Unknown arg: " << s << "\n";
      return false;
    }
  }
  return true;
}

void Mkdir(const std::string& d) {
  struct stat st;
  if (stat(d.c_str(), &st) == 0) return;
  ::mkdir(d.c_str(), 0755);
}

pid_t Spawn(const std::string& exe, const std::string& game_dir, int me) {
  pid_t pid = fork();
  if (pid == 0) {
    char me_str[8];
    std::snprintf(me_str, sizeof(me_str), "%d", me);
    char* argv[] = {
        const_cast<char*>(exe.c_str()),
        const_cast<char*>("--game-dir"), const_cast<char*>(game_dir.c_str()),
        const_cast<char*>("--me"), me_str,
        nullptr};
    execv(exe.c_str(), argv);
    std::cerr << "execv failed for " << exe << ": " << std::strerror(errno)
              << "\n";
    _exit(127);
  }
  return pid;
}

}  // namespace

}  // namespace c4

int main(int argc, char** argv) {
  c4::Args args;
  if (!c4::Parse(argc, argv, &args)) return 1;
  c4::Mkdir(args.game_dir);

  // Wipe any stale lock.
  ::unlink((args.game_dir + "/.lock").c_str());
  ::unlink((args.game_dir + "/moves.log").c_str());

  c4::Board init;
  init.Reset();
  c4::SaveBoardToFile(args.game_dir + "/board.txt", init);

  std::cout << "Arbiter spawning:\n  P1: " << args.p1 << "\n  P2: " << args.p2
            << "\nGame dir: " << args.game_dir << "\n";

  pid_t p1 = c4::Spawn(args.p1, args.game_dir, 1);
  pid_t p2 = c4::Spawn(args.p2, args.game_dir, 2);

  // Render loop.
  int last_moves = -1;
  c4::Board last;
  while (true) {
    c4::Board b{};
    if (c4::LoadBoardFromFile(args.game_dir + "/board.txt", &b)) {
      if (b.move_count != last_moves) {
        last_moves = b.move_count;
        last = b;
        std::cout << "\n--- After ply " << b.move_count
                  << " (next: " << +b.turn << ") ---\n";
        std::cout << b.ToAscii();
        std::cout.flush();
      }
      if (b.status != c4::kOngoing) break;
    }
    int status = 0;
    pid_t r = waitpid(-1, &status, WNOHANG);
    if (r > 0) {
      // A child exited; check if game ended.
      if (c4::LoadBoardFromFile(args.game_dir + "/board.txt", &b)) {
        if (b.status != c4::kOngoing) {
          last = b;
          break;
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(args.render_ms));
  }

  // Reap any remaining children.
  for (pid_t p : {p1, p2}) {
    int s = 0;
    if (waitpid(p, &s, WNOHANG) == 0) {
      // Still alive: send SIGTERM.
      ::kill(p, SIGTERM);
      waitpid(p, &s, 0);
    }
  }

  std::cout << "\n=== FINAL BOARD ===\n" << last.ToAscii();
  const char* result_str = "ongoing?";
  switch (last.status) {
    case c4::kP1Won: result_str = "Player 1 (X) wins"; break;
    case c4::kP2Won: result_str = "Player 2 (O) wins"; break;
    case c4::kDraw:  result_str = "Draw"; break;
    default: break;
  }
  std::cout << "Result: " << result_str << "  ("
            << static_cast<int>(last.move_count) << " plies)\n";

  // One-line summary to results.txt for tournament aggregation.
  {
    std::string s_path = args.game_dir + "/result.txt";
    FILE* f = std::fopen(s_path.c_str(), "w");
    if (f != nullptr) {
      std::fprintf(f, "p1=%s\np2=%s\nstatus=%d\nplies=%d\n",
                   args.p1.c_str(), args.p2.c_str(),
                   static_cast<int>(last.status),
                   static_cast<int>(last.move_count));
      std::fclose(f);
    }
  }
  return 0;
}
