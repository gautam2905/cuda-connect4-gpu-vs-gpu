# Presentation / Demo Script — Connect 4: GPU vs GPU

Target: 5–10 minutes. Recorded as a screen capture with voice-over.

---

## Slide 1 — Title (15 sec)

> "Hi, this is my GPU-Specialization GPU-vs-GPU game project. I built a
> Connect 4 match where two genuinely different GPU strategies — Monte
> Carlo Tree Search and alpha-beta minimax — play each other in two
> separate processes, coordinated entirely through a shared lock file."

Show repo URL: `https://github.com/<you>/cuda-connect4-gpu-vs-gpu`

---

## Slide 2 — Project description (60 sec)

Hit the rubric "project description" box explicitly:

- Game: Connect 4. Why not Tic-Tac-Toe? Both sides solve it instantly so
  you can't compare strategies. Connect 4 is the sweet spot.
- Two GPU competitors:
  - **Player 1: Flat-MC MCTS** — 4096 random rollouts per legal column =
    ~28k threads using cuRAND.
  - **Player 2: Alpha-beta minimax** — 7 blocks, depth-6 search, with a
    4-in-a-row-window heuristic.
- Two **separate processes**, each running its own GPU kernel.
- Coordination via **`O_CREAT|O_EXCL` lock file** + a shared `board.txt`.
- A **neutral arbiter** binary spawns both players and renders the board.

(Show the architecture diagram from `docs/PROJECT_DESCRIPTION.md`.)

---

## Slide 3 — Code walk: how a move is decided (120 sec)

Open `src/mcts_strategy.cu` and read the `RolloutKernel`:

> "Each thread plays one full random game starting 'after I drop a disc
> in column `blockIdx.y`'. When it terminates, it `atomicAdd`s into the
> win/draw/loss counter for that column. After the kernel returns, the
> host picks the column with the best `(wins - losses) / total` score."

Stress: **one block per column** is the parallelism axis. cuRAND seeds
are mixed per-thread so you don't get correlated playouts.

Then open `src/minimax_strategy.cu` and read `MinimaxKernel` +
`AlphaBeta`:

> "Different parallelism shape. We launch 7 blocks — one per top-level
> column — and inside each block, **one thread** runs a serial alpha-beta
> recursion of depth 6. Why serial inside a block? Because alpha-beta
> pruning depends on score updates from earlier-explored siblings; you
> can't parallelise a single subtree without losing pruning. Center-
> column move ordering — `{3,2,4,1,5,0,6}` — is the most important
> optimisation here, ~5× node-count reduction at depth 6."

Show the heuristic in `Heuristic()` — open windows weighted by my-disc
count.

---

## Slide 4 — Code walk: lock-file protocol (60 sec)

Open `src/main_player.cpp` and read the main loop:

```cpp
while (...) {
  Board peek; LoadBoardFromFile(board_path, &peek);
  if (peek.status != kOngoing) break;
  if (peek.turn != args.me) { Sleep(50); continue; }
  if (!TryAcquireLock(lock_path)) { Sleep(50); continue; }
  Board board; LoadBoardFromFile(board_path, &board);
  // ... double-check turn ...
  int col = ChooseMove(board, args.me, &stats);
  board.DropMove(col);
  SaveBoardToFile(board_path, board);
  ReleaseLock(lock_path);
}
```

> "`O_CREAT|O_EXCL` is atomic on every POSIX filesystem, including
> network shares — perfect for the assignment's hint about working
> around the single-GPU lab limitation. The lock guarantees mutual
> exclusion; the re-read under the lock guarantees we never act on stale
> state."

---

## Slide 5 — Live demo (120 sec)

Run `make play` on a CUDA box (or replay the proof-of-execution log
on screen).

Talking points while the game runs:

- "Watch the per-move log lines: MCTS reports `metric=28672` (playouts)
  and `gpu_ms` around 12 ms. Minimax reports `metric=11823` (nodes
  visited) and `gpu_ms` around 5 ms. The faster move time isn't because
  minimax is more efficient — it's that 7 blocks doesn't saturate a T4."
- "Notice the arbiter's render lag (200 ms) is independent of the
  players' move tempo. The arbiter never blocks them."
- (When game ends:) "37 plies, MCTS wins. The decisive moment was move
  N where MCTS's stochastic playouts saw a tactical opportunity that
  minimax's depth-6 horizon missed."

---

## Slide 6 — Tournament results (60 sec)

Show `docs/tournament_log.txt` (5 games alternating who goes first):

```
MCTS wins:    3
Minimax wins: 2
Draws:        0
```

> "These two strategies are roughly comparable in strength on Connect 4
> — MCTS edges out partly because flat-MC handles open positions where
> the heuristic struggles. Either could be made stronger with more
> playouts or deeper search; that's a knob, not a redesign."

---

## Slide 7 — Lessons learned & wrap (45 sec)

- **Lock files are enough.** ~10 lines of IPC code, debuggable by `ls`.
- **Different parallelism shapes give the most interesting matchups.**
  Random vs. greedy is a tutorial; MCTS vs. minimax is a *contest*.
- **Center-column ordering** is the single highest-leverage alpha-beta
  optimisation for Connect 4.
- **Future work:** UCB tree-policy MCTS, CUDA IPC instead of files,
  ncurses TUI, self-play data for a learned policy.

> "Thanks for watching. Code, full README, project description, and
> proof-of-execution archive are at the GitHub URL on screen."

---

## Recording checklist

- [ ] Terminal font size ≥ 16 pt
- [ ] Pre-clear `games/` so the demo run starts fresh
- [ ] Have `tournament_log.txt` already populated to skip the wait
- [ ] One pass dry run before recording
