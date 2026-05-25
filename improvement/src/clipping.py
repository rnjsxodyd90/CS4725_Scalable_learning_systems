import math

import torch


def clip_by_l2_norm(vectors: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    vectors: [n, d]
    returns clipped vectors with norm at most threshold.
    """
    norms = torch.norm(vectors, dim=1, keepdim=True).clamp_min(1e-12)
    scale = torch.clamp(threshold / norms, max=1.0)
    return vectors * scale


def static_clip(vectors: torch.Tensor, c: float) -> torch.Tensor:
    if c is None:
        raise ValueError("static clipping requires c")
    return clip_by_l2_norm(vectors, c)


def arc_clip(vectors: torch.Tensor, f_arc: int) -> torch.Tensor:
    """
    Adaptive Robust Clipping.

    Given n input vectors, ARC sets:
        k = floor(2 * (f/n) * (n-f))
    and clips all vectors to the norm of the (k+1)-th largest vector.

    In 0-indexed code, sorted_norms[k] is the (k+1)-th largest norm.
    """
    n = vectors.shape[0]

    if f_arc <= 0:
        return vectors

    if 2 * f_arc >= n:
        raise ValueError(f"ARC requires f < n/2, got f={f_arc}, n={n}")

    norms = torch.norm(vectors, dim=1)
    sorted_norms, _ = torch.sort(norms, descending=True)

    k = math.floor(2.0 * (f_arc / n) * (n - f_arc))
    k = min(max(k, 0), n - 1)

    threshold = sorted_norms[k].item()
    return clip_by_l2_norm(vectors, threshold)


def apply_clipping(vectors: torch.Tensor, mode: str, f_arc: int = None, static_c: float = None):
    if mode == "none":
        return vectors
    if mode == "static":
        return static_clip(vectors, static_c)
    if mode == "arc":
        return arc_clip(vectors, f_arc)
    raise ValueError(f"Unknown clipping mode: {mode}")
