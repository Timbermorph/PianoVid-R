# Checkpoints

Download the files from the [release](https://github.com/Timbermorph/PianoLite/releases/tag/v1.0)
into this directory. Each entry lists the config it was trained with and the decoding
thresholds (onset / note termination) selected on the validation split of its training
data; pass them to `predict.py`, and to `pianolite.evaluate --skip-val` for transfer.

| File | Config | Trained on | Thresholds |
|---|---|---|---|
| `pianolite_joint_pianovid_r.pth` (notes + fingers) | `pianovid_r/pianolite_joint.yml` | PianoVid-R | 0.70 / 0.70 |
| `pianolite_transcription_pianovid_r.pth` (notes only) | `pianovid_r/pianolite_transcription.yml` | PianoVid-R | 0.70 / 0.70 |
| `pianolite_transcription_pianovam.pth` | `pianovam/pianolite_transcription.yml` | PianoVAM | 0.65 / 0.70 |
| `pianolite_fewshot_pianovam_k1.pth`, `_k1_3k.pth` | `fewshot/pianovam_k1.yml` | PianoVid-R, then 1 PianoVAM recording | 0.65 / 0.70, 0.70 / 0.70 |
| `pianolite_fewshot_pianovam_k3.pth`, `_k3_3k.pth` | `fewshot/pianovam_k3.yml` | PianoVid-R, then 3 PianoVAM recordings | 0.70 / 0.70 |
| `pianolite_fewshot_pianovam_k10.pth`, `_k10_3k.pth` | `fewshot/pianovam_k10.yml` | PianoVid-R, then 10 PianoVAM recordings | 0.70 / 0.70 |
| `pianolite_fewshot_pianovam_k30.pth`, `_k30_3k.pth` | `fewshot/pianovam_k30.yml` | PianoVid-R, then 30 PianoVAM recordings | 0.70 / 0.70 |

The few-shot files without a suffix are taken after 10k fine-tuning updates, the `_3k`
files after 3k updates.

Load a checkpoint in Python with `pianolite.evaluate.load_checkpoint(net, path)` after
`net = pianolite.model.build_model(config["model"])`.
