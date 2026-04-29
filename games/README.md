# games/

Each match writes its working files here:

```
games/<match-name>/
  board.txt       shared game state (see src/board.h for format)
  .lock           presence-only turn mutex (deleted between turns)
  moves.log       append-only history, one line per ply
  result.txt      final status + plies, written by the arbiter
```

The `sample_match_*` directories are committed so reviewers can see
exactly what a finished game looks like without running anything. They
were produced by the lock-file protocol with CPU stand-in players
(deterministic heuristic) — the GPU players (`player_mcts`,
`player_minimax`) use the same protocol but produce *different* games
each run because MCTS is stochastic.
