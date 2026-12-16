# Checkpoints

Download the files from the [v1.0 release](https://github.com/Timbermorph/PianoVid-R/releases/tag/v1.0)
into this directory; each file is at
`https://github.com/Timbermorph/PianoVid-R/releases/download/v1.0/<file>`, for example

```bash
wget -P checkpoints https://github.com/Timbermorph/PianoVid-R/releases/download/v1.0/pianolite_joint_pianovid_r.pth
``` Each entry lists the config it was trained with and the decoding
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

SHA-256 of the released files:

```
b7ce58328d73705c8cdfe8cb431eae029056b2196cf1e8183d62a16494158f83  pianolite_fewshot_pianovam_k1.pth
450e3106a1e80519d0f3bb7cf876b5adee64fb0487b52ba8036547483b7bf75b  pianolite_fewshot_pianovam_k10.pth
24cb9bc25e6a240299b6139a0b075e3332f81c5bd211f8b68eae0d29ca3e60f1  pianolite_fewshot_pianovam_k10_3k.pth
a148e35cd6173418cfc1673d2f32be3c6887606113d793f9a56480cb6a6369a6  pianolite_fewshot_pianovam_k1_3k.pth
ad98ce4e59cf0b4741ca0aed2c41b4ca07318a77aaa5ef0c4187372eabf7aad2  pianolite_fewshot_pianovam_k3.pth
a212b4ece9bcc5e8ea11513ca84daec0f06b8668b4837f958efad1d45a3218b9  pianolite_fewshot_pianovam_k30.pth
cbb7a979d1d864f6c42165c8adb2c7637ec193ba39a78e91fb955a04f03ec9cc  pianolite_fewshot_pianovam_k30_3k.pth
a992c0de9034f70ae103456dc0ef7c86af54672bca30a08fdd5f1e04ec999a04  pianolite_fewshot_pianovam_k3_3k.pth
125410d05e20d075e3793fac003130048f32f56a9db3c37a288500b653481ab3  pianolite_joint_pianovid_r.pth
4c7f313b7ea11822ac383ad173c66d77c002eaf098b711fac19f0d5eb863c3a1  pianolite_transcription_pianovam.pth
bb645e6700cb6b6250497c8825e15e4c56b9dd58dbaa9d31478176d39ec37e2c  pianolite_transcription_pianovid_r.pth
```
