from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class TrainConfig:
    dataset: str = "mnist"
    heterogeneity: str = "high"
    alpha: float = 0.1
    attack: str = "sign_flip"
    seed: int = 1
    n_workers: int = 15
    f_true: int = 3
    clipping: str = "fa_mad"
    static_c: Optional[float] = None
    f_arc: Optional[int] = None
    steps: int = 1000
    batch_size: int = 25
    lr: float = 0.1
    beta: float = 0.9
    weight_decay: float = 1e-4
    eval_every: int = 50
    use_nnm: bool = True
    device: str = "cpu"
    mad_lambda: float = 2.5
    iqr_lambda: float = 1.5
    gap_z: float = 3.0
    min_clip_quantile: float = 0.5
    cosine_floor: float = 0.0
    cosine_softness: float = 0.15
    adaptive_attack_taus: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0)
    def resolved_f_arc(self) -> int:
        return self.f_true if self.f_arc is None else self.f_arc
