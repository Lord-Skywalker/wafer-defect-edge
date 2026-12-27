import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

DATA_DIR = Path("data/processed")
CHECKPOINT_PATH = Path("outputs/checkpoints/baseline_best.pt")
METRICS_DIR = Path("outputs/metrics")
HISTORY_PATH = METRICS_DIR / "baseline_history.json"
CM_PATH = METRICS_DIR / "baseline_val_cm.png"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_label_map(path: Path) -> tuple[dict[str, int], list[str]]:
    with open(path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    classes = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    return label_map, classes


def compute_class_weights(train_labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute normalized sqrt inverse-frequency weights from train counts only (mean = 1.0)."""
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero-count class found in train split: {counts}")
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return weights.astype(np.float32)


def to_3ch_binary(batch_u8: torch.Tensor) -> torch.Tensor:
    """Expand (B, H, W) uint8 wafer maps (0=bg, 1=pass, 2=defect) to (B, 3, H, W) float."""
    return torch.stack((batch_u8 == 0, batch_u8 == 1, batch_u8 == 2), dim=1).float()


def apply_d4_augment(x: torch.Tensor) -> torch.Tensor:
    """Sync-free per-sample dihedral D4 augmentation via three vectorized torch.where ops."""
    b = x.shape[0]
    dev = x.device
    flip_w = torch.rand((b, 1, 1), device=dev) < 0.5
    flip_h = torch.rand((b, 1, 1), device=dev) < 0.5
    do_t = torch.rand((b, 1, 1), device=dev) < 0.5

    x = torch.where(flip_w, x.flip(-1), x)
    x = torch.where(flip_h, x.flip(-2), x)
    x = torch.where(do_t, x.transpose(-2, -1), x)
    return x


def reset_bn_stats(model: nn.Module) -> None:
    """Reset running mean/var statistics on all BatchNorm2d layers."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()


@torch.no_grad()
def recalibrate_bn(
    model: nn.Module,
    train_maps_gpu: torch.Tensor,
    max_samples: int = 20480,
    batch_size: int = 256,
    seed: int = 42,
) -> None:
    """Recompute exact cumulative BatchNorm2d stats in FP32 on a fixed unaugmented train subset."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved_momenta = [m.momentum for m in bn_layers]

    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None

    n_total = train_maps_gpu.shape[0]
    n_sub = min(max_samples, n_total)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    subset_idx = torch.randperm(n_total, generator=gen)[:n_sub].to(train_maps_gpu.device)

    model.train()
    for start in range(0, n_sub, batch_size):
        batch_idx = subset_idx[start : start + batch_size]
        x = to_3ch_binary(train_maps_gpu[batch_idx]).to(memory_format=torch.channels_last)
        model(x)

    for m, mom in zip(bn_layers, saved_momenta):
        m.momentum = mom
    model.eval()


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class WaferEdgeCNN(nn.Module):
    """Lightweight residual CNN with single GAP -> Linear head for Forward-Pass CAM."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 9,
        stem_channels: int = 32,
        stage_channels: list[int] | None = None,
        stage_strides: list[int] | None = None,
        blocks_per_stage: int = 2,
    ) -> None:
        super().__init__()
        if stage_channels is None:
            stage_channels = [32, 64, 128, 192]
        if stage_strides is None:
            stage_strides = [1, 2, 2, 2]

        self.model_config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "stem_channels": stem_channels,
            "stage_channels": list(stage_channels),
            "stage_strides": list(stage_strides),
            "blocks_per_stage": blocks_per_stage,
        }

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        stages = []
        in_ch = stem_channels
        for out_ch, stride in zip(stage_channels, stage_strides):
            blocks = [ResBlock(in_ch, out_ch, stride=stride)]
            for _ in range(blocks_per_stage - 1):
                blocks.append(ResBlock(out_ch, out_ch, stride=1))
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch

        self.stages = nn.Sequential(*stages)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def check_peak_vram(
    model: nn.Module,
    criterion: nn.Module,
    batch_size: int,
    device: torch.device,
) -> None:
    if device.type != "cuda":
        print("CUDA not available; skipping peak VRAM check.")
        return

    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    dummy_u8 = torch.randint(0, 3, (batch_size, 64, 64), dtype=torch.uint8, device=device)
    dummy_y = torch.randint(0, 9, (batch_size,), dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        x = to_3ch_binary(dummy_u8).to(memory_format=torch.channels_last)
        logits = model(x)
        loss = criterion(logits, dummy_y)
    loss.backward()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"Peak VRAM check (total incl. GPU tensors, batch_size={batch_size}, fp16): {peak_mb:.1f} MB")

    del dummy_u8, dummy_y, x, logits, loss
    reset_bn_stats(model)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


@torch.no_grad()
def compute_val_acc(
    model: nn.Module,
    maps_gpu: torch.Tensor,
    labels_gpu: torch.Tensor,
    batch_size: int,
    use_amp: bool,
) -> float:
    """Fast eval-mode accuracy pass (used to log raw_val_acc before BN recalibration)."""
    model.eval()
    n = maps_gpu.shape[0]
    correct = torch.zeros((), dtype=torch.long, device=maps_gpu.device)

    for start in range(0, n, batch_size):
        x_u8 = maps_gpu[start : start + batch_size]
        y = labels_gpu[start : start + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(to_3ch_binary(x_u8).to(memory_format=torch.channels_last))
        correct += (logits.argmax(dim=1) == y).sum()

    return float(correct.item()) / max(n, 1)


def run_epoch(
    model: nn.Module,
    maps_gpu: torch.Tensor,
    labels_gpu: torch.Tensor,
    batch_size: int,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    augment: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    is_train = optimizer is not None
    model.train(is_train)

    use_amp = device.type == "cuda"
    n = maps_gpu.shape[0]
    order = torch.randperm(n, device=device) if is_train else None

    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    all_preds: list[torch.Tensor] = []

    for start in range(0, n, batch_size):
        if order is not None:
            batch_idx = order[start : start + batch_size]
            x_u8 = maps_gpu[batch_idx]
            y = labels_gpu[batch_idx]
        else:
            x_u8 = maps_gpu[start : start + batch_size]
            y = labels_gpu[start : start + batch_size]

        if augment:
            x_u8 = apply_d4_augment(x_u8)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                x = to_3ch_binary(x_u8).to(memory_format=torch.channels_last)
                logits = model(x)
                loss = criterion(logits, y)

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.detach().to(torch.float64) * y.shape[0]

        if not is_train:
            all_preds.append(logits.detach().argmax(dim=1))

    avg_loss = float(total_loss.item()) / max(n, 1)
    if is_train:
        return avg_loss, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return avg_loss, labels_gpu.cpu().numpy(), torch.cat(all_preds).cpu().numpy()


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized recall")

    n = len(classes)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=40, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Baseline Validation Confusion Matrix (row-normalized with raw counts)")

    for i in range(n):
        for j in range(n):
            pct = cm_norm[i, j] * 100.0
            raw = cm[i, j]
            color = "white" if cm_norm[i, j] >= 0.55 else "black"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({raw})",
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WaferEdgeCNN baseline on WM-811K.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    label_map, classes = load_label_map(DATA_DIR / "label_map.json")
    num_classes = len(classes)

    print("Loading wafer_maps.npy and metadata.csv...")
    maps = np.load(DATA_DIR / "wafer_maps.npy")
    metadata = pd.read_csv(DATA_DIR / "metadata.csv")
    labels = metadata["label_id"].to_numpy(dtype=np.int64)

    # Use train and val splits ONLY (never touch test during training)
    train_idx = np.flatnonzero(metadata["split"].to_numpy() == "train")
    val_idx = np.flatnonzero(metadata["split"].to_numpy() == "val")
    print(f"Loaded {maps.shape} ({maps.dtype}) | train={len(train_idx)}, val={len(val_idx)}")

    weights_np = compute_class_weights(labels[train_idx], num_classes=num_classes)
    class_weights = torch.from_numpy(weights_np).to(device)
    print("Normalized sqrt inverse-freq class weights (train only, mean=1.0):")
    for cls_name, w in zip(classes, weights_np):
        print(f"  {cls_name:10s}: {w:.4f}")

    # Move train and val uint8 maps and int64 labels onto GPU once, then free CPU arrays
    train_maps_gpu = torch.from_numpy(maps[train_idx]).to(device)
    train_labels_gpu = torch.from_numpy(labels[train_idx]).to(device)
    val_maps_gpu = torch.from_numpy(maps[val_idx]).to(device)
    val_labels_gpu = torch.from_numpy(labels[val_idx]).to(device)
    del maps, metadata, labels, train_idx, val_idx

    if device.type == "cuda":
        data_mb = (
            train_maps_gpu.nbytes
            + train_labels_gpu.nbytes
            + val_maps_gpu.nbytes
            + val_labels_gpu.nbytes
        ) / (1024 ** 2)
        print(f"Moved train+val tensors to GPU: {data_mb:.1f} MB")

    model = WaferEdgeCNN(in_channels=3, num_classes=num_classes).to(
        device, memory_format=torch.channels_last
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"WaferEdgeCNN total parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    check_peak_vram(model, criterion, args.batch_size, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.epochs >= 5:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=2
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - 2
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[2]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_macro_f1 = -1.0
    best_epoch = -1

    print()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()

        train_loss, _, _ = run_epoch(
            model=model,
            maps_gpu=train_maps_gpu,
            labels_gpu=train_labels_gpu,
            batch_size=args.batch_size,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            augment=True,
        )

        # Quick raw val accuracy before exact BN recalibration
        raw_val_acc = compute_val_acc(
            model=model,
            maps_gpu=val_maps_gpu,
            labels_gpu=val_labels_gpu,
            batch_size=args.batch_size,
            use_amp=use_amp,
        )

        # Exact cumulative BN recalibration in FP32 on fixed unaugmented train subset
        recalibrate_bn(
            model=model,
            train_maps_gpu=train_maps_gpu,
            max_samples=20480,
            batch_size=args.batch_size,
            seed=args.seed,
        )

        val_loss, y_true, y_pred = run_epoch(
            model=model,
            maps_gpu=val_maps_gpu,
            labels_gpu=val_labels_gpu,
            batch_size=args.batch_size,
            criterion=criterion,
            device=device,
            augment=False,
        )
        scheduler.step()

        val_acc = float((y_true == y_pred).mean())
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        elapsed = time.perf_counter() - t0
        lr_now = float(optimizer.param_groups[0]["lr"])

        print(
            f"Epoch {epoch:02d}/{args.epochs} | time={elapsed:5.1f}s | lr={lr_now:.2e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"raw_val_acc={raw_val_acc:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "time_sec": round(elapsed, 3),
                "lr": lr_now,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "raw_val_acc": raw_val_acc,
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
            }
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": {
                        k: v.detach().contiguous() for k, v in model.state_dict().items()
                    },
                    "model_config": model.model_config,
                    "label_map": label_map,
                    "classes": classes,
                    "val_macro_f1": val_macro_f1,
                    "val_acc": val_acc,
                    "raw_val_acc": raw_val_acc,
                    "val_loss": val_loss,
                    "class_weights": weights_np.tolist(),
                    "args": vars(args),
                },
                CHECKPOINT_PATH,
            )

    print(f"\nBest val Macro-F1: {best_macro_f1:.4f} at epoch {best_epoch}")
    print(f"Reloading best checkpoint from {CHECKPOINT_PATH}...")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    eval_model = WaferEdgeCNN(**ckpt["model_config"]).to(
        device, memory_format=torch.channels_last
    )
    eval_model.load_state_dict(ckpt["model_state_dict"])
    eval_model.eval()

    val_loss, y_true, y_pred = run_epoch(
        model=eval_model,
        maps_gpu=val_maps_gpu,
        labels_gpu=val_labels_gpu,
        batch_size=args.batch_size,
        criterion=criterion,
        device=device,
        augment=False,
    )

    print("\nValidation classification report (best checkpoint):")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )

    per_class_f1 = f1_score(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    best_per_class_f1 = {name: float(score) for name, score in zip(classes, per_class_f1)}

    payload = {
        "best_epoch": int(ckpt["epoch"]),
        "best_val_macro_f1": float(ckpt["val_macro_f1"]),
        "best_val_acc": float(ckpt["val_acc"]),
        "best_val_loss": float(val_loss),
        "best_per_class_f1": best_per_class_f1,
        "total_params": int(total_params),
        "model_config": ckpt["model_config"],
        "class_weights": ckpt["class_weights"],
        "label_map": label_map,
        "args": vars(args),
        "history": history,
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved history and metrics to {HISTORY_PATH}")

    save_confusion_matrix(y_true, y_pred, classes, CM_PATH)
    print(f"Saved confusion matrix to {CM_PATH}")


if __name__ == "__main__":
    main()
