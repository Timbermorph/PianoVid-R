"""Train PianoLite from a YAML config.

    python -m pianolite.train --config configs/pianovid_r/pianolite_joint.yml

The run directory is <paths.models_dir>/<experiment.name>/. `last.pth` is written after
every epoch and is the checkpoint used for evaluation; decoding thresholds are selected
afterwards on the validation split with `pianolite.evaluate --select-thresholds`.
Training resumes automatically from an existing `last.pth` in the run directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import optim
from torch.utils.data import DataLoader

from .data import PianoDataset, collate_clips
from .losses import TASK_WEIGHTS, fingering_loss, transcription_loss
from .model import build_model


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_config(path: str) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle)


def build_dataset(dataset_cfg: dict, split: str, seed: int, **overrides) -> PianoDataset:
    """Build the dataset of one split from the `dataset` section of a config."""
    root = dataset_cfg.get("data_root")
    if not root:
        raise ValueError("dataset.data_root is empty: set it to the dataset directory (see dataset/README.md)")
    cfg = {**dataset_cfg, **overrides}
    resolve = lambda p: None if not p else str(p if Path(p).is_absolute() else Path(root) / p)   # relative to data_root
    return PianoDataset(
        data_root=root,
        dataset_csv=resolve(cfg.get("csv_path") or "dataset.csv"),
        split=split,
        num_clips_per_chunk=cfg.get("num_clips_per_chunk", 1),
        val_num_clips_per_chunk=cfg.get("val_num_clips_per_chunk", 8),
        clip_len=cfg.get("clip_len", 25),
        grayscale=cfg.get("grayscale", True),
        use_augmentation=cfg.get("use_augmentation", True),
        spatial_augmentation=cfg.get("spatial_augmentation", True),
        spatial_augmentation_strength=float(cfg.get("spatial_augmentation_strength", 3.0)),
        input_width_resize=cfg.get("input_width_resize", 792),
        input_width_pad=cfg.get("input_width_pad", 9),
        finger_label_dir=resolve(cfg.get("finger_label_dir")),
        full_sweep=cfg.get("full_sweep", False),
        dense_eval_stride=cfg.get("dense_eval_stride"),
        seed=seed,
    )


def extract_state_dict(obj) -> dict:
    if isinstance(obj, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
    return {k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in obj.items()}


def cosine_warmup(optimizer, total_updates: int, warmup_ratio: float, start_factor: float, min_lr: float):
    """Linear warm-up from `start_factor` x lr, then cosine decay to `min_lr`; stepped per update."""
    warmup_updates = int(round(total_updates * warmup_ratio))

    def make(base_lr: float):
        floor = min_lr / base_lr

        def factor(step: int) -> float:
            if warmup_updates > 0 and step < warmup_updates:
                if warmup_updates == 1:
                    return 1.0
                return start_factor + (1.0 - start_factor) * step / float(warmup_updates - 1)
            progress = min(1.0, max(0.0, (step - warmup_updates) / float(max(1, total_updates - warmup_updates))))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return factor

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[make(float(g["lr"])) for g in optimizer.param_groups])


class Trainer:
    def __init__(self, net, loader, optimizer, scheduler, cfg: dict, device, run_dir: Path):
        self.net, self.loader, self.optimizer, self.scheduler = net, loader, optimizer, scheduler
        self.device, self.run_dir = device, run_dir
        self.epochs = int(cfg["epochs"])
        self.accumulation = int(cfg.get("gradient_accumulation_steps", 1))
        self.max_grad_norm = cfg.get("max_grad_norm")
        self.frame_loss_mode = str(cfg.get("frame_loss_mode", "balanced_support"))
        self.hard_negative_fraction = float(cfg.get("onset_hard_negative_fraction", 0.10))
        self.task_weights = {**TASK_WEIGHTS, **(cfg.get("multitask_loss_weights") or {})}
        self.finger_weight = float(cfg.get("finger_aux_weight", 0.0))
        if self.finger_weight > 0 and getattr(net, "finger_head", None) is None:
            raise ValueError("training.finger_aux_weight > 0 requires model.kwargs.finger_aux_classes = 11")
        self.save_at_steps = {int(n) for n in (cfg.get("save_at_optimizer_steps") or [])}
        self.use_amp = device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if str(cfg.get("amp_dtype", "bfloat16")).lower() in {"bfloat16", "bf16"} else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.optimizer_step = 0
        self.start_epoch = 0

    def save_last(self, epoch: int) -> None:
        tmp = self.run_dir / "last.pth.tmp"
        torch.save({"epoch": epoch, "model": self.net.state_dict(), "optim": self.optimizer.state_dict(),
                    "sched": self.scheduler.state_dict(), "optimizer_step": self.optimizer_step,
                    "scaler": self.scaler.state_dict()}, tmp)
        os.replace(tmp, self.run_dir / "last.pth")

    def resume(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(extract_state_dict(ckpt["model"]))
        self.optimizer.load_state_dict(ckpt["optim"])
        self.scheduler.load_state_dict(ckpt["sched"])
        self.scaler.load_state_dict(ckpt.get("scaler", {}) or self.scaler.state_dict())
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.optimizer_step = int(ckpt.get("optimizer_step", 0))
        print(f"[train] resumed from {path} at epoch {self.start_epoch}")

    def _step(self) -> None:
        if self.max_grad_norm is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=float(self.max_grad_norm), error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer_step += 1
        self.scheduler.step()
        if self.optimizer_step in self.save_at_steps:
            torch.save(self.net.state_dict(), self.run_dir / f"step_{self.optimizer_step}.pth")

    def train_epoch(self) -> dict:
        self.net.train()
        total, n, pending = 0.0, 0, 0
        finger_count = finger_correct = 0
        start = time.time()
        for step, (x, y, _) in enumerate(self.loader, 1):
            if x.numel() == 0:
                continue
            if pending == 0:
                self.optimizer.zero_grad(set_to_none=True)
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, dtype=torch.float32, non_blocking=True)    # float targets keep the 0.5 shoulders
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                logits = self.net(x)                                           # [B, T, 4, 88]
                loss, _ = transcription_loss(logits.reshape(-1, 4, 88), y[:, :, :5].reshape(-1, 5, 88),
                                             self.frame_loss_mode, self.hard_negative_fraction, self.task_weights)
                if self.finger_weight > 0:
                    f_loss, count, correct = fingering_loss(self.net.last_finger_logits, y[:, :, 5])
                    loss = loss + self.finger_weight * f_loss
                    finger_count += count
                    finger_correct += correct
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at batch {step}")
            self.scaler.scale(loss / self.accumulation).backward()
            pending += 1
            if pending == self.accumulation:
                self._step()
                pending = 0
            total += loss.item() * y.size(0)
            n += y.size(0)
            if step % 100 == 0:
                print(f"  step {step} | {time.time() - start:.0f}s | loss {total / n:.4f}")
        if pending > 0:                     # a shorter final accumulation group still averages its microbatches
            correction = self.accumulation / pending
            if correction != 1.0:
                for p in self.net.parameters():
                    if p.grad is not None:
                        p.grad.mul_(correction)
            self._step()
        if n == 0:
            raise RuntimeError("training epoch produced no samples")
        stats = {"loss": total / n, "time_s": time.time() - start}
        if self.finger_weight > 0:
            stats["finger_accuracy"] = finger_correct / max(finger_count, 1)
        return stats

    def fit(self) -> None:
        for epoch in range(self.start_epoch, self.epochs):
            self.loader.dataset.set_epoch(epoch)
            stats = self.train_epoch()
            print(f"[train] epoch {epoch + 1}/{self.epochs} | " + " | ".join(f"{k} {v:.4f}" for k, v in stats.items())
                  + f" | lr {self.optimizer.param_groups[0]['lr']:.2e} | updates {self.optimizer_step}")
            self.save_last(epoch)


def main():
    parser = argparse.ArgumentParser(description="Train PianoLite")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    train_cfg, dataset_cfg, model_cfg = config["training"], config["dataset"], config["model"]
    seed = int(train_cfg.get("seed", 2026))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_dir = config.get("paths", {}).get("models_dir") or "runs"
    run_dir = Path(models_dir) / config["experiment"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_used.json").write_text(json.dumps(config, indent=2))

    dataset = build_dataset(dataset_cfg, "train", seed)
    loader = DataLoader(dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
                        num_workers=int(train_cfg.get("num_workers", 8)), pin_memory=True,
                        collate_fn=collate_clips, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(seed))

    net = build_model(model_cfg).to(device)
    optimizer = optim.AdamW(net.parameters(), lr=float(train_cfg["learning_rate"]),
                            betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
                            weight_decay=float((train_cfg.get("optimizer_params") or {}).get("weight_decay", 0.05)))
    sch = train_cfg.get("scheduler") or {}
    accumulation = int(train_cfg.get("gradient_accumulation_steps", 1))
    total_updates = int(train_cfg["epochs"]) * math.ceil(len(loader) / accumulation)
    scheduler = cosine_warmup(optimizer, total_updates, float(sch.get("warmup_ratio", 0.05)),
                              float(sch.get("warmup_start_factor", 0.1)), float(sch.get("min_lr", 7e-7)))

    if "pretrained_weights" in model_cfg and not model_cfg["pretrained_weights"]:
        raise ValueError("model.pretrained_weights is empty: set it to the checkpoint to fine-tune from")
    trainer = Trainer(net, loader, optimizer, scheduler, train_cfg, device, run_dir)
    if (run_dir / "last.pth").exists():
        trainer.resume(run_dir / "last.pth")
    elif model_cfg.get("pretrained_weights"):
        # fine-tuning (few-shot adaptation) starts from a PianoVid-R checkpoint
        state = extract_state_dict(torch.load(model_cfg["pretrained_weights"], map_location="cpu"))
        missing, unexpected = net.load_state_dict(state, strict=False)
        print(f"[train] initialized from {model_cfg['pretrained_weights']} | "
              f"missing {len(missing)} | unexpected {len(unexpected)}")
    print(f"[train] {len(dataset)} training chunks | {total_updates} updates | run dir {run_dir}")
    trainer.fit()


if __name__ == "__main__":
    main()
