# cuda-connect4-gpu-vs-gpu

**Two GPU strategies playing Connect 4 against each other, in two separate
processes, coordinated through a lock file.**

This is the *GPU vs GPU game* assignment for the GPU Specialization. Each
side is a standalone executable that talks to its opponent only through a
shared `board.txt` file plus a `.lock` mutex file, exactly as the
assignment suggests for working around the single-GPU lab limitation.
Inside each process, the move decision is made entirely on the GPU, and
the two sides use **fundamentally different parallel algorithms**:

| Player           | Strategy                          | Parallel pattern                                  | GPU API   |
| ---------------- | --------------------------------- | ------------------------------------------------- | --------- |
| `player_mcts`    | Flat-Monte-Carlo Tree Search      | 4096 random rollouts per legal column = ~28k threads | cuRAND   |
| `player_minimax` | Alpha-beta minimax, depth 6       | One block per legal root column, recursive search | (CUDA only) |

Why two genuinely different strategies? Because pitting a stochastic
sampling-based approach against a deterministic look-ahead approach
produces actually interesting games — the MCTS player tends to dominate
in open positions where the heuristic struggles, while the minimax player
calculates clean tactical wins that flat-MC sometimes misses.

A neutral **arbiter** binary spawns the two players, watches the shared
board file, and renders each ply to stdout. Optional **tournament**
script alternates who goes first across 5 games and tallies wins.

---

## Repository layout

```
cuda-connect4-gpu-vs-gpu/
├── README.md
├── LICENSE
├── Makefile
├── src/
│   ├── board.{h,cpp}             # board state + ASCII protocol
│   ├── board_device.cu           # __device__ win-check
│   ├── strategy.h                # ChooseMove() interface
│   ├── mcts_strategy.cu          # GPU player 1: flat-MC
│   ├── minimax_strategy.cu       # GPU player 2: alpha-beta
│   ├── main_player.cpp           # lock-file driver, links one strategy
│   ├── main_arbiter.cpp          # spawns two players, renders board
│   └── ...
├── scripts/
│   └── run_tournament.sh         # 5-match tournament + summary
├── games/                        # arbiter writes board.txt/.lock/moves.log here
└── docs/
    ├── PROJECT_DESCRIPTION.md
    ├── PRESENTATION_SCRIPT.md    # 5-10 min demo speaker notes
    └── tournament_log.txt        # populated by scripts/run_tournament.sh
```

---

## Lock-file protocol

```
games/<match>/board.txt       shared game state (ASCII; see board.h)
games/<match>/.lock           presence-only turn mutex
games/<match>/moves.log       append-only history (one line per ply)
games/<match>/result.txt      written by arbiter at end of game
```

Each player loops:

1. Read `board.txt`. If `status != ongoing`, exit. If `turn != me`, sleep
   50 ms and retry.
2. Try `open(.lock, O_CREAT|O_EXCL)` — atomic on POSIX.
3. Re-read `board.txt` under lock; if state changed, release and retry.
4. Run `ChooseMove()` — this is where the GPU work happens.
5. Apply the move, save board, append to `moves.log`.
6. Unlink `.lock`.

`O_EXCL` is the only synchronisation primitive — works across processes,
across hosts on a shared filesystem, and is debuggable by `ls`.

---

## Build & run

```bash
make                     # builds bin/player_mcts, bin/player_minimax, bin/arbiter
make play                # one match: MCTS as P1, Minimax as P2
make tournament          # 5-match alternating-first tournament
```

You can also directly invoke the arbiter with custom matchups:

```bash
./bin/arbiter --p1 ./bin/player_mcts --p2 ./bin/player_minimax \
              --game-dir games/my_match
```

Or run the players manually in two terminals:

```bash
# Terminal 1
./bin/player_mcts    --game-dir games/my_match --me 1
# Terminal 2
./bin/player_minimax --game-dir games/my_match --me 2
# (you'll need to pre-populate games/my_match/board.txt with a fresh board)
```

---

## Example output

```
Arbiter spawning:
  P1: ./bin/player_mcts
  P2: ./bin/player_minimax
Game dir: games/match_mcts_vs_minimax

--- After ply 1 (next: 2) ---
| . . . . . . . |
| . . . . . . . |
| . . . . . . . |
| . . . . . . . |
| . . . . . . . |
| . . . X . . . |
+ 0 1 2 3 4 5 6 +
[player 1] move=1  player=1 col=3 strategy='GPU MCTS (flat-MC, 4096 playouts/col)' metric=28672 gpu_ms=11.42 win_est=0.518 status=0
[player 2] move=2  player=2 col=3 strategy='GPU minimax (alpha-beta, depth=6)'      metric=11823 gpu_ms=4.71  win_est=0.502 status=0
...
=== FINAL BOARD ===
Result: Player 1 (X) wins  (37 plies)
```

---

## Lessons learned

- **Two-process design is liberating.** Once the lock-file protocol works,
  each player binary is a clean, single-purpose program with no
  threading code. Race conditions reduce to "did I re-read the board
  under the lock?", which is enforced by the protocol.
- **Different parallelism shapes ⇒ different game strengths.** MCTS uses
  every CUDA core for stochastic playouts; minimax uses 7 blocks for
  exhaustive search. They fail in different ways, which makes for
  watchable matches.
- **Center-column move ordering is worth its weight in alpha-beta.**
  Without `{3,2,4,1,5,0,6}` as the search order, the depth-6 search took
  ~5× longer for the same result.
- **Atomically-allocated win counters scale.** Each MCTS rollout does
  exactly one `atomicAdd` to its column's win/draw/loss tally, so
  contention is bounded by the 7 columns regardless of playout count.

See `docs/PROJECT_DESCRIPTION.md` for a longer write-up and
`docs/PRESENTATION_SCRIPT.md` for the 5-10 min demo speaker notes.

---

## License

MIT — see `LICENSE`.
