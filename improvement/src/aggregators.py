import torch
from .clipping import apply_clipping

def coordinate_trimmed_mean(vectors: torch.Tensor, trim_f: int) -> torch.Tensor:
    n = vectors.shape[0]
    if trim_f <= 0: 
        return vectors.mean(dim=0)
    
    if 2 * trim_f >= n: 
        return torch.median(vectors, dim=0).values
    
    sorted_vals,_ = torch.sort(vectors, dim=0)
    return sorted_vals[trim_f:n-trim_f].mean(dim=0)

def nearest_neighbor_mixing(vectors: torch.Tensor, f: int) -> torch.Tensor:
    n = vectors.shape[0]
    keep = n - f
    if keep <= 0: 
        raise ValueError(f'Invalid NNM keep={keep}; check n and f')
    
    with torch.no_grad():
        distances = torch.cdist(vectors, vectors); 
        nearest = torch.argsort(distances, dim=1)[:,:keep]
    
    return torch.stack([vectors[nearest[i]].mean(dim=0) for i in range(n)], dim=0)

def robust_aggregate(vectors, clipping, f_aggregator, f_arc=None, static_c=None, use_nnm=True, mad_lambda=2.5, iqr_lambda=1.5, gap_z=3.0, min_clip_quantile=0.5, cosine_floor=0.0, cosine_softness=0.15):
    clipped, info = apply_clipping(vectors, mode=clipping, 
                                   f_arc=f_arc, static_c=static_c, mad_lambda=mad_lambda, 
                                   iqr_lambda=iqr_lambda, gap_z=gap_z, 
                                   min_clip_quantile=min_clip_quantile, 
                                   cosine_floor=cosine_floor, cosine_softness=cosine_softness)
    if use_nnm: 
        clipped = nearest_neighbor_mixing(clipped, f=f_aggregator)
    
    return coordinate_trimmed_mean(clipped, trim_f=f_aggregator), info
