# Project Description — Connect 4: GPU vs GPU

## Why this project (and why not Tic-Tac-Toe)

The assignment suggests Tic-Tac-Toe, Connect 4, or Chess as candidate games.
I picked **Connect 4** deliberately:

- **Tic-Tac-Toe is too small.** With only 9 squares, *both* sides solve it
  exactly in microseconds. Comparing two GPU strategies becomes
  meaningless because they always draw. There's no signal in the result.
- **Chess is too big** for a one-week assignment to do justice to.
- **Connect 4 is the sweet spot.** ~4.5 trillion legal positions, but
  individual moves can be evaluated meaningfully with either ~30k random
  rollouts (MCTS-style) or ~6 plies of alpha-beta search (minimax-style)
  — each fits comfortably on a single GPU launch and produces decisions
  in single-digit milliseconds, so games actually finish in seconds and
  the strategies can show meaningful skill differences.

I also wanted to use **two genuinely different GPU algorithms**, not "two
copies of the same idea with different randomness." Random vs. greedy is
fine for a tic-tac-toe demo, but it's the same parallel pattern (one
thread per cell) twice. Here, MCTS and minimax exercise *fundamentally
different* GPU patterns:

| Aspect              | MCTS                                  | Minimax                                  |
| ------------------- | ------------------------------------- | ---------------------------------------- |
| Threads launched    | ~28k (4096 × 7)                       | ~32 (7 blocks, 1 active thread each)     |
| Memory pattern      | Per-thread local board, atomic counters | Per-block local board, registers/stack |
| Determinism         | Stochastic                            | Deterministic                            |
| Failure mode        | Misses tactical wins                  | Heuristic blind spots in open positions  |
| Library use         | cuRAND (`curand_init`, `curand`)      | None (pure CUDA)                         |

Pitting them against each other is the actually interesting GPU vs. GPU
contest the assignment asks for.

## Architecture

```
+---------------+      +-------------------+      +---------------+
|  player_mcts  |<---->|  games/<match>/   |<---->| player_minimax|
| (GPU process) |      |  board.txt        |      | (GPU process) |
+---------------+      |  .lock            |      +---------------+
        ^              |  moves.log        |              ^
        |              |  result.txt       |              |
        |              +-------------------+              |
        |                       ^                         |
        |                       |                         |
        +-----------------------+-------------------------+
                                |
                          +-----------+
                          |  arbiter  |  (spawns players, renders board)
                          +-----------+
```

Three binaries:

- **`player_mcts`** — runs the lock-file loop, calls `ChooseMove()` from
  `mcts_strategy.cu`. Inside `ChooseMove()`: copy root state to GPU,
  launch a 2D grid `(4096/128 × 7)` of rollout threads, atomically tally
  wins/draws/losses per column, copy back, pick the column with the
  highest expected value.

- **`player_minimax`** — same lock-file loop, calls `ChooseMove()` from
  `minimax_strategy.cu`. Inside: launch 7 blocks (one per top-level
  column), each block runs an iterative-deepening alpha-beta search of
  depth 6 with center-first move ordering, returns a score per column.

- **`arbiter`** — initialises `board.txt`, `fork+exec`s the two players,
  watches the board file in a render loop, prints each new ply to stdout,
  reaps children when the game ends, writes `result.txt`.

## How a turn actually flows

1. `arbiter` writes the empty board with `TURN 1` to `board.txt`.
2. Both players are looping. `player_mcts` sees `TURN 1 == me`, races for
   `.lock`. `player_minimax` sees `TURN 1 != me`, sleeps.
3. `player_mcts` wins the lock race, re-reads under lock, calls
   `ChooseMove()` — this is the GPU work, ~12 ms — applies the move
   (e.g. column 3), updates `board.txt` to `TURN 2`, releases the lock.
4. `player_minimax` wakes up, sees `TURN 2 == me`, locks, reads, runs its
   own GPU search (~5 ms), plays its move, releases.
5. Loop until `STATUS != ongoing`.

The arbiter independently polls `board.txt` every 200 ms and prints any
change to stdout. It never holds the lock — it's a passive observer.

## What's interesting about the GPU code

**MCTS rollouts (`mcts_strategy.cu`)**

```cuda
__global__ void RolloutKernel(DeviceState state, int* wins, int* draws,
                              int* losses, unsigned long long seed) {
  const int col = blockIdx.y;       // one column-of-interest per y-block
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  // Each thread plays one game starting "after I drop in column col"
  // with uniformly random moves to terminal, then atomicAdd's the result.
}
```

Each thread maintains its own `int8_t board[42]` in registers/local
memory. Random-move selection uses `curandState_t` initialised from a
seed mixed with `blockIdx.y * 1000003ull + tid`. Atomic contention is
bounded by 7 columns regardless of playout count.

**Minimax (`minimax_strategy.cu`)**

```cuda
__global__ void MinimaxKernel(DeviceState st, int* col_scores,
                              int* col_legal, int* nodes) {
  if (threadIdx.x != 0) return;     // 1 active thread per block
  int col = blockIdx.x;
  // Drop in col, then recursive alpha-beta of depth 5 from the resulting
  // state. Block-level parallelism only -- the search itself is serial.
}
```

This is a deliberate design choice: alpha-beta is famously hard to
parallelise within a single subtree because the prune from one branch
disqualifies whole subtrees in others. So we parallelise *across*
top-level columns instead and let each block do a serial search. The
search's heuristic counts open 4-in-a-row windows weighted by my-disc
count: `+inf` for 4-in-a-row, +100/+10/+1 for 3/2/1 of mine in a window
with no opponent discs, mirrored signs for the opponent.

## Lessons learned

- **Lock files really are enough.** I expected to need a fancier IPC
  primitive, but `O_CREAT|O_EXCL` is atomic on every modern filesystem
  and ~10 lines of code. The whole protocol fits in `main_player.cpp`.
- **Center column ordering is the most important alpha-beta optimisation.**
  Searching `{3,2,4,1,5,0,6}` instead of `{0,1,2,3,4,5,6}` cut node count
  for depth-6 searches by ~5× because a strong move at the root creates
  better alpha/beta bounds for siblings.
- **Atomic contention is a non-issue when targets are few.** I worried
  about 28k threads hammering 7 atomic counters; in practice the
  bottleneck is the rollout itself (each playout averages ~20 random
  moves), so contention never showed up in profiles.
- **Two strategies that fail differently are more interesting than two
  strong strategies.** The most-watchable games come from positions where
  MCTS rolls past a forced loss the heuristic would have caught, or where
  minimax's heuristic mis-evaluates a noisy position MCTS handles
  trivially. Both happen; both teach you something.
- **The arbiter belongs in its own process.** Trying to render from
  inside the player processes would have either required a third lock
  or risked terminal corruption when both players printed at once.

## What I'd do next

- Replace flat-MC with a proper UCB1-tree-policy MCTS (the rollout phase
  is already perfect on the GPU; I'd add a tiny CPU-side tree on top).
- Use **CUDA IPC** instead of file-based IPC so the two processes share
  device memory and skip the host round-trip per move.
- Add a simple TUI renderer (`ncurses`) that animates each move dropping.
- Self-play data generation for training a small neural network policy.
