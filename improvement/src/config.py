from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainConfig:
    dataset: str = "mnist"
    heterogeneity: str = "high"  # moderate, high, extreme
    alpha: float = 0.1
    attack: str = "sign_flip"

    seed: int = 0
    n_workers: int = 15
    f_true: int = 3

    # ARC assumption. Used only when clipping == "arc".
    f_arc: Optional[int] = None

    # Aggregator assumption. By default this should stay equal to f_true
    # in the f-misspecification experiment, so that only ARC is misspecified.
    f_aggregator: Optional[int] = None

    clipping: str = "arc"  # arc, static, none
    static_c: Optional[float] = None

    steps: int = 1000
    batch_size: int = 25
    lr: float = 0.1
    beta: float = 0.9
    weight_decay: float = 1e-4
    eval_every: int = 50

    use_nnm: bool = True
    device: str = "cpu"

    # For adaptive FOE/ALIE grid search. Keep small for coursework feasibility.
    adaptive_attack_taus: tuple = (0.5, 1.0, 2.0, 5.0, 10.0)

    def resolved_f_arc(self) -> int:
        return self.f_true if self.f_arc is None else self.f_arc

    def resolved_f_aggregator(self) -> int:
        return self.f_true if self.f_aggregator is None else self.f_aggregator
