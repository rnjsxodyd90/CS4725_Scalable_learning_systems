import random
from typing import Callable, Optional
import torch
from .aggregators import robust_aggregate

def sign_flip_attack(honest_messages, f_true):
    return (-honest_messages.mean(dim=0)).repeat(f_true,1)

def mimic_attack(honest_messages, f_true, aggregate_kwargs: Optional[dict]=None):
    n_honest = honest_messages.shape[0]
    if aggregate_kwargs is None:
        return honest_messages[random.randrange(n_honest)].repeat(f_true, 1)
    
    honest_mean = honest_messages.mean(dim=0)
    best_score = None
    best = None

    for i in range(n_honest):
        byz = honest_messages[i].repeat(f_true,1)
        all_messages = torch.cat([honest_messages,byz], dim=0)
        
        with torch.no_grad(): 
            agg,_ = robust_aggregate(all_messages, **aggregate_kwargs)
            score = torch.norm(agg - honest_mean).item()
        
        if best_score is None or score > best_score: 
            best_score = score
            best = byz

    return best

def alie_attack(honest_messages, f_true, z=1.0):
    mean = honest_messages.mean(dim=0)
    std = honest_messages.std(dim=0, unbiased=False)
    
    return (mean - z * std).repeat(f_true, 1)

def foe_attack(honest_messages, f_true, tau=2.0):
    mean=honest_messages.mean(dim=0)
    
    return ((1.0 - tau) * mean).repeat(f_true, 1)

def choose_adaptive_tau(attack_builder: Callable, honest_messages, 
                        f_true, tau_grid, aggregate_kwargs):
    
    honest_mean = honest_messages.mean(dim=0)
    best_score = None
    best = None
    for tau in tau_grid:
        byz = attack_builder(honest_messages, f_true, tau)
        all_messages = torch.cat([honest_messages,byz], dim=0)
        
        with torch.no_grad(): 
            agg,_ = robust_aggregate(all_messages, **aggregate_kwargs)
            score = torch.norm(agg - honest_mean).item()
        
        if best_score is None or score > best_score: 
            best_score = score
            best = byz

    return best

def build_byzantine_messages(attack, honest_messages, f_true, 
                             aggregate_kwargs=None, tau_grid=(0.5,1.0,2.0,5.0,10.0), 
                             adv_momenta=None):
    if f_true == 0: 
        return torch.empty(0, honest_messages.shape[1], device=honest_messages.device)
    if attack=='sign_flip': 
        return sign_flip_attack(honest_messages, f_true)
    if attack=='mimic': 
        return mimic_attack(honest_messages, f_true, aggregate_kwargs)
    if attack=='label_flip':
        if adv_momenta is None: 
            raise ValueError('label_flip requires adv_momenta')
        
        return adv_momenta[:f_true]
    if attack=='alie': 
        return alie_attack(honest_messages, f_true, z=1.0)
    if attack=='foe': 
        return foe_attack(honest_messages, f_true, tau=2.0)
    if attack=='alie_adaptive': 
        return choose_adaptive_tau(lambda h,f,t: alie_attack(h,f,z=t), 
                                   honest_messages, f_true, tau_grid, aggregate_kwargs)
    if attack=='foe_adaptive': 
        return choose_adaptive_tau(lambda h,f,t: foe_attack(h,f,tau=t), 
                                   honest_messages, f_true, tau_grid, aggregate_kwargs)
    raise ValueError(f'Unknown attack: {attack}')
