import torch

from .clipping import apply_clipping


def coordinate_trimmed_mean(vectors: torch.Tensor, trim_f: int) -> torch.Tensor:
    """
    Coordinate-wise trimmed mean.

    For each coordinate:
    - sort the n submitted values
    - remove the trim_f smallest and trim_f largest values
    - average the rest
    """
    n = vectors.shape[0]

    if trim_f <= 0:
        return vectors.mean(dim=0)

    if 2 * trim_f >= n:
        return torch.median(vectors, dim=0).values

    sorted_vals, _ = torch.sort(vectors, dim=0)
    return sorted_vals[trim_f:n - trim_f].mean(dim=0)


def nearest_neighbor_mixing(vectors: torch.Tensor, f: int) -> torch.Tensor:
    """
    NNM-style preprocessing.

    For each submitted vector, average its n-f nearest neighbors, including itself.
    This is a compact implementation suitable for project experimentation.

    Exact author-code behavior should be checked if you claim bit-level reproduction.
    """
    n = vectors.shape[0]
    keep = n - f
    if keep <= 0:
        raise ValueError(f"Invalid NNM keep={keep}; check n and f")

    with torch.no_grad():
        distances = torch.cdist(vectors, vectors)
        nearest = torch.argsort(distances, dim=1)[:, :keep]

    return torch.stack([vectors[nearest[i]].mean(dim=0) for i in range(n)], dim=0)


def robust_aggregate(
    vectors: torch.Tensor,
    clipping: str,
    f_aggregator: int,
    f_arc: int = None,
    static_c: float = None,
    use_nnm: bool = True,
) -> torch.Tensor:
    """
    Pipeline used in these experiments:
        clipping -> NNM -> CWTM

    This matches the idea that clipping is a pre-aggregation step and CWTM composed
    with NNM is the robust aggregation configuration used in the proposal.
    """
    clipped = apply_clipping(vectors, mode=clipping, f_arc=f_arc, static_c=static_c)

    if use_nnm:
        clipped = nearest_neighbor_mixing(clipped, f=f_aggregator)

    return coordinate_trimmed_mean(clipped, trim_f=f_aggregator)
