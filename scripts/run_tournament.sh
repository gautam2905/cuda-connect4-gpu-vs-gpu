#!/usr/bin/env bash
# Plays 5 matches alternating who goes first, then summarises results.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p docs games
LOG="docs/tournament_log.txt"
: > "$LOG"

declare -i mcts_wins=0 mm_wins=0 draws=0

for i in 1 2 3 4 5; do
  if (( i % 2 == 1 )); then
    P1=./bin/player_mcts
    P2=./bin/player_minimax
    LABEL="match_${i}_mcts_first"
  else
    P1=./bin/player_minimax
    P2=./bin/player_mcts
    LABEL="match_${i}_minimax_first"
  fi
  GD="games/${LABEL}"
  rm -rf "$GD"
  echo "===== Match $i ($LABEL): P1=$(basename $P1) P2=$(basename $P2) ====="    | tee -a "$LOG"
  ./bin/arbiter --p1 "$P1" --p2 "$P2" --game-dir "$GD" --max-moves 60            | tee -a "$LOG"

  STATUS=$(awk -F= '/^status=/{print $2}' "$GD/result.txt")
  case "$STATUS" in
    1)  if [[ "$(basename $P1)" == "player_mcts" ]]; then
          ((mcts_wins+=1)); RES="MCTS wins"
        else ((mm_wins+=1));   RES="Minimax wins"
        fi ;;
    2)  if [[ "$(basename $P2)" == "player_mcts" ]]; then
          ((mcts_wins+=1)); RES="MCTS wins"
        else ((mm_wins+=1));   RES="Minimax wins"
        fi ;;
    3)  ((draws+=1)); RES="Draw" ;;
    *)  RES="Unknown ($STATUS)" ;;
  esac
  echo "Result: $RES"                                                            | tee -a "$LOG"
  echo                                                                           | tee -a "$LOG"
done

{
  echo "===== Tournament summary ====="
  echo "MCTS wins:   $mcts_wins"
  echo "Minimax wins: $mm_wins"
  echo "Draws:       $draws"
} | tee -a "$LOG"
