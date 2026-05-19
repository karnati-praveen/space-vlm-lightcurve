"""Run inference with a trained SpaceVLM checkpoint.

Examples:
    python infer.py --checkpoint checkpoints/final.pt --target "Pi Mensae" --n-samples 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import GPT2Tokenizer

sys.path.insert(0, str(Path(__file__).parent / "src"))

from space_vlm import Config, SpaceVLM, fetch_lightcurves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SpaceVLM inference")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--target", default="Pi Mensae")
    p.add_argument("--radius", type=float, default=15.0)
    p.add_argument("--max-stars", type=int, default=5)
    p.add_argument("--n-samples", type=int, default=3, help="Number of chunks to caption")
    p.add_argument("--output-dir", default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading checkpoint {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = Config(**ckpt["config"])

    tokenizer = GPT2Tokenizer.from_pretrained(cfg.llm_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = SpaceVLM(llm_name=cfg.llm_name, seq_len=cfg.seq_len, vision_out_dim=cfg.vision_out_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    chunks, captions = fetch_lightcurves(
        target=args.target,
        radius=args.radius,
        author=cfg.author,
        max_stars=args.max_stars,
        seq_len=cfg.seq_len,
        step=cfg.step,
    )
    if not chunks:
        raise SystemExit("No light-curve chunks fetched.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(args.n_samples, len(chunks))
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        wave = torch.tensor(chunks[i], dtype=torch.float32).view(1, 1, -1).to(device)
        prediction = model.generate_explanation(wave, tokenizer)
        truth = captions[i]
        print("\n--- sample", i + 1, "---")
        print("ground truth:", truth)
        print("prediction  :", prediction)

        axes[i].plot(np.asarray(chunks[i]), color="navy")
        axes[i].set_title(f"pred: {prediction[:80]}", fontsize=9)
        axes[i].set_xlabel("time step")
        axes[i].set_ylabel("flux (norm)")

    plt.tight_layout()
    out_path = out_dir / "predictions.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nSaved prediction grid -> {out_path}")


if __name__ == "__main__":
    main()
