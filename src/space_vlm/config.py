from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass
class Config:
    target: str = "Pi Mensae"
    radius: float = 15.0
    author: str = "SPOC"
    max_stars: int = 30000

    seq_len: int = 256
    step: int = 128

    batch_size: int = 32
    epochs: int = 10
    lr: float = 5e-5

    llm_name: str = "distilgpt2"
    vision_out_dim: int = 512

    checkpoint_dir: str = "checkpoints"
    log_dir: str = "runs"
    output_dir: str = "outputs"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text()))
