#!/usr/bin/env bash
# Zero-shot transfer of the PianoVid-R transcription model, then few-shot adaptation on PianoVAM.
# The thresholds of the source model are reused on the target (no selection on the target test set).
#   bash scripts/transfer.sh checkpoints/pianolite_transcription_pianovid_r.pth 0.70 0.70
set -euo pipefail
WEIGHTS=$1; THR=$2; TERM=$3

for TARGET in pianovid_r_to_pianovam pianovid_r_to_r3s; do
  python -m pianolite.evaluate --config configs/transfer/$TARGET.yml --weights "$WEIGHTS" \
      --threshold "$THR" --termination-threshold "$TERM" --skip-val --output runs/$TARGET.json
done

# few-shot: set model.pretrained_weights in configs/fewshot/*.yml to $WEIGHTS first;
# thresholds are selected on the adaptation recordings (the validation split of fewshot_k*.csv)
for K in 1 3 10 30; do
  python -m pianolite.train --config configs/fewshot/pianovam_k$K.yml
  python -m pianolite.evaluate --config configs/fewshot/pianovam_k$K.yml --weights runs/fewshot_pianovam_k$K/last.pth
done
