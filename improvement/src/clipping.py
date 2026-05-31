import math
from typing import Dict, Tuple
import torch
import torch.nn.functional as F
EPS=1e-12

def clip_by_l2_norm(vectors: torch.Tensor, threshold: float) -> torch.Tensor:
    norms = torch.norm(vectors, dim=1, keepdim=True).clamp_min(EPS)
    return vectors * torch.clamp(threshold / norms, max=1.0)

def robust_norm_stats(norms: torch.Tensor) -> Dict[str,float]:
    median = torch.median(norms)
    mad = torch.median(torch.abs(norms - median))

    q25 = torch.quantile(norms, 0.25)
    q75 = torch.quantile(norms, 0.75)
    iqr = q75 - q25

    return {
        'median':median.item(),
        'mad':mad.item(),
        'mad_sigma':(1.4826*mad).item(),
        'q25':q25.item(),
        'q75':q75.item(),
        'iqr':iqr.item()
    }

def static_clip(vectors, c):
    if c is None:
        raise ValueError('static clipping requires c')

    return clip_by_l2_norm(vectors, c), {
        'threshold':float(c),
        'method':'static'
    }

def arc_clip(vectors, f_arc):
    n = vectors.shape[0]
    if f_arc is None:
        raise ValueError('arc clipping requires f_arc')
    if f_arc <= 0:
        return vectors, {
            'threshold':float(torch.norm(vectors, dim=1).max().item()),
            'k':0,
            'method':'arc'
        }
    if 2 * f_arc >= n:
        raise ValueError(f'ARC requires f < n/2, got f={f_arc}, n={n}')

    norms = torch.norm(vectors, dim=1)
    sorted_norms,_ = torch.sort(norms, descending=True)

    k = math.floor(2.0 * (f_arc / n) * (n - f_arc))
    k = min(max(k,0), n-1)

    threshold = sorted_norms[k].item()
    return clip_by_l2_norm(vectors, threshold), {
        'threshold':float(threshold),
        'k':int(k),
        'method':'arc'
    }

def Adaptive_arc_clipping(vectors):
    n = vectors.shape[0]

    norms = torch.norm(vectors, dim=1)
    sorted_norms,_ = torch.sort(norms, descending=True)

    #calculate difference in gradient direction
    G = vectors
    G_norm = F.normalize(G, p=2, dim=1)
    #cos_sim = G_norm @ G_norm.T

    #angles = torch.rad2deg(torch.acos(cos_sim.clamp(-1.0, 1.0)))

    mean_grad = G.mean(dim=0)
    mean_grad = F.normalize(mean_grad, dim=0)

    deviation = G_norm @ mean_grad
    angles_to_mean = torch.rad2deg(torch.acos(deviation.clamp(-1.0, 1.0))) # returns vector of angles
    angle_info = robust_norm_stats(angles_to_mean)
    est_angle = angles_to_mean >= angle_info["q75"]
    est_k_angle = torch.sum(est_angle)
    #print(est_k_angle)

    #calculate difference in gradients via std and mean
    grad_size_info = robust_norm_stats(norms)
    #(norms)
    #print(grad_size_info)
    est_size = norms >= grad_size_info["q75"]
    est_k_size = torch.sum(est_size)
    #print(est_k_size)

    f_arc = (est_k_size + est_k_angle) / 2

    k = k = math.floor(2.0 * (f_arc / n) * (n - f_arc))
    k = min(max(k,0), n-1)

    threshold = sorted_norms[k].item()
    return clip_by_l2_norm(vectors, threshold), {
        'threshold':float(threshold),
        'k':int(k),
        'method':'Adaptive_arc_clipping'
    }

def fa_mad_clip(vectors, mad_lambda=2.5, min_clip_quantile=0.5):
    norms = torch.norm(vectors, dim=1)
    stats = robust_norm_stats(norms)

    threshold = stats['median'] + mad_lambda * max(stats['mad_sigma'], EPS)
    threshold = max(threshold, torch.quantile(norms, min_clip_quantile).item(), EPS)

    out = clip_by_l2_norm(vectors, threshold)
    stats.update({
        'threshold':float(threshold),
        'mad_lambda':float(mad_lambda),
        'method':'fa_mad'}
    )

    return out, stats

def fa_iqr_clip(vectors, iqr_lambda=1.5, min_clip_quantile=0.5):
    norms = torch.norm(vectors, dim=1)
    stats = robust_norm_stats(norms)

    threshold = stats['q75'] + iqr_lambda * max(stats['iqr'], EPS)
    threshold = max(threshold, torch.quantile(norms, min_clip_quantile).item(), EPS)

    out = clip_by_l2_norm(vectors, threshold)
    stats.update({
        'threshold':float(threshold),
        'iqr_lambda':float(iqr_lambda),
        'method':'fa_iqr'
    }
    )
    return out, stats

def fa_gap_clip(vectors, gap_z=3.0, min_clip_quantile=0.5):
    norms = torch.norm(vectors, dim=1)
    sorted_norms,_ = torch.sort(norms)

    n = norms.numel()
    if n < 4:
        return fa_mad_clip(vectors, 2.5, min_clip_quantile)

    diffs = sorted_norms[1:]-sorted_norms[:-1]
    diff_med = torch.median(diffs)
    diff_mad = torch.median(torch.abs(diffs - diff_med))
    diff_scale = 1.4826 * diff_mad + EPS

    start = max(int(math.floor(min_clip_quantile * n)), 1)
    z = (diffs[start-1:]-diff_med) / diff_scale
    max_z, local_idx = torch.max(z, dim=0)
    global_idx = (start - 1) + int(local_idx.item())

    if max_z.item() >= gap_z:
        threshold = sorted_norms[global_idx].item()
        out = clip_by_l2_norm(vectors, threshold)
        return out, {
            'threshold':float(threshold),
            'gap_z':float(gap_z),
            'max_gap_z':float(max_z.item()),
            'gap_index':int(global_idx),
            'method':'fa_gap'
            }

    out, stats = fa_mad_clip(vectors, 2.5, min_clip_quantile)
    stats.update({
        'method':'fa_gap_fallback_mad',
        'gap_z':float(gap_z),
        'max_gap_z':float(max_z.item())
    })

    return out, stats

def fa_cos_mad_clip(vectors, mad_lambda=2.5, min_clip_quantile=0.5,
                    cosine_floor=0.0, cosine_softness=0.15):
    clipped, stats = fa_mad_clip(vectors, mad_lambda, min_clip_quantile)

    center = torch.median(clipped, dim=0).values
    center_norm = torch.norm(center).clamp_min(EPS)
    vec_norms = torch.norm(clipped, dim=1).clamp_min(EPS)

    cos = (clipped @ center) / (vec_norms * center_norm)
    scale = torch.sigmoid((cos - cosine_floor) / max(cosine_softness, EPS)).clamp(0,1)

    out = clipped * scale.view(-1, 1)
    stats.update({
        'method':'fa_cos_mad',
        'cosine_floor':float(cosine_floor),
        'cosine_softness':float(cosine_softness),
        'mean_cos':float(cos.mean().item()),
        'mean_direction_scale':float(scale.mean().item())
    })

    return out, stats

def apply_clipping(vectors, mode, **kwargs):
    if mode=='none':
        return vectors, {
            'threshold':float(torch.norm(vectors, dim=1).max().item()),
            'method':'none'
        }
    if mode=='static':
        return static_clip(vectors, kwargs.get('static_c'))
    if mode=='arc':
        return arc_clip(vectors, kwargs.get('f_arc'))
    if mode=='Adaptive_arc_clipping':
        return Adaptive_arc_clipping(vectors)
    if mode=='fa_mad':
        return fa_mad_clip(vectors, kwargs.get('mad_lambda',2.5), kwargs.get('min_clip_quantile',0.5))
    if mode=='fa_iqr':
        return fa_iqr_clip(vectors, kwargs.get('iqr_lambda',1.5), kwargs.get('min_clip_quantile',0.5))
    if mode=='fa_gap':
        return fa_gap_clip(vectors, kwargs.get('gap_z',3.0), kwargs.get('min_clip_quantile',0.5))
    if mode=='fa_cos_mad':
        return fa_cos_mad_clip(vectors, kwargs.get('mad_lambda',2.5), kwargs.get('min_clip_quantile',0.5), kwargs.get('cosine_floor',0.0), kwargs.get('cosine_softness',0.15))

    raise ValueError(f'Unknown clipping mode: {mode}')

if __name__ == "__main__":
    zero_grad = torch.zeros((1,500))
    ones_grad = torch.ones((8,500))
    int_grad = torch.randint(1,10,(1,500))
    rand_grad = torch.rand(size=(4,500))
    grad = torch.cat((rand_grad,ones_grad),0)
    print(grad.shape)
    direction = Adaptive_arc_clipping(grad)
    print(direction[0])
    #print(torch.std(direction,dim=0))
