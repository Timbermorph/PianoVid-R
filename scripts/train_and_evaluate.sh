#!/usr/bin/env bash
# Train PianoLite on PianoVid-R, select the decoding thresholds on validation, report test,
# and evaluate fingering at the selected thresholds.
#   bash scripts/train_and_evaluate.sh configs/pianovid_r/pianolite_joint.yml
set -euo pipefail
CONFIG=${1:-configs/pianovid_r/pianolite_joint.yml}
NAME=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['experiment']['name'])" "$CONFIG")
RUN=runs/$NAME

python -m pianolite.train --config "$CONFIG"
python -m pianolite.evaluate --config "$CONFIG" --weights "$RUN/last.pth" --output "$RUN/eval.json"

if grep -q "finger_aux_classes" "$CONFIG"; then
  read -r THR TERM < <(python -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['threshold'], r['termination_threshold'])" "$RUN/eval.json")
  python -m pianolite.fingering --config "$CONFIG" --weights "$RUN/last.pth" --threshold "$THR" --termination-threshold "$TERM"
fi
