"""Train the SpaceVLM end-to-end.

Examples:
    python train.py --epochs 10 --batch-size 32
    python train.py --resume checkpoints/last.pt
    python train.py --config my_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer

sys.path.insert(0, str(Path(__file__).parent / "src"))

from space_vlm import Config, SpaceVLM, build_dataset, fetch_lightcurves


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        if cap[0] < 7:
            print(
                "WARNING: GPU compute capability < 7.0 (e.g. Kaggle P100). "
                "PyTorch may be unstable. Falling back to CPU is safer."
            )
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("Using CPU (slow).")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SpaceVLM")
    p.add_argument("--config", type=str, default=None, help="Path to JSON config (overrides defaults)")
    p.add_argument("--target", type=str)
    p.add_argument("--radius", type=float)
    p.add_argument("--max-stars", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seq-len", type=int)
    p.add_argument("--checkpoint-dir", type=str)
    p.add_argument("--output-dir", type=str)
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    p.add_argument("--save-every", type=int, default=1, help="Checkpoint every N epochs")
    return p.parse_args()


def merge_config(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.config) if args.config else Config()
    overrides = {
        "target": args.target,
        "radius": args.radius,
        "max_stars": args.max_stars,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seq_len": args.seq_len,
        "checkpoint_dir": args.checkpoint_dir,
        "output_dir": args.output_dir,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def save_checkpoint(path: Path, model, optimizer, epoch: int, history: list, cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "config": cfg.__dict__,
        },
        path,
    )
    print(f"  saved checkpoint -> {path}")


def plot_history(history: list, out_path: Path) -> None:
    if not history:
        return
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SpaceVLM training loss")
    plt.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  saved loss curve -> {out_path}")


def main() -> None:
    args = parse_args()
    cfg = merge_config(args)
    device = pick_device()

    ckpt_dir = Path(cfg.checkpoint_dir)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config_used.json")

    chunks, captions = fetch_lightcurves(
        target=cfg.target,
        radius=cfg.radius,
        author=cfg.author,
        max_stars=cfg.max_stars,
        seq_len=cfg.seq_len,
        step=cfg.step,
    )

    tokenizer = GPT2Tokenizer.from_pretrained(cfg.llm_name)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset(chunks, captions, tokenizer)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = SpaceVLM(llm_name=cfg.llm_name, seq_len=cfg.seq_len, vision_out_dim=cfg.vision_out_dim).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr)

    start_epoch = 0
    history: list[float] = []
    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"]
        history = ckpt.get("history", [])

    print(f"\nTraining for {cfg.epochs} epochs (starting at {start_epoch + 1}) on {len(dataset)} samples.")
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in loader:
            lc = batch["light_curve"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)

            optimizer.zero_grad()
            loss = model(lc, ids, mask, pad_token_id=tokenizer.pad_token_id)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / max(len(loader), 1)
        history.append(avg)
        print(f"Epoch [{epoch + 1}/{cfg.epochs}] loss={avg:.4f}")

        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch + 1, history, cfg)

    save_checkpoint(ckpt_dir / "final.pt", model, optimizer, cfg.epochs, history, cfg)
    plot_history(history, out_dir / "loss_curve.png")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
