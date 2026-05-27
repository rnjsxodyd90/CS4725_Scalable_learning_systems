from dataclasses import asdict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from .aggregators import robust_aggregate
from .attacks import build_byzantine_messages
from .config import TrainConfig
from .data import InfiniteLoader, load_dataset, make_worker_partitions
from .models import SmallMNISTCNN
from .utils import device_from_arg, set_seed
from .vector_ops import gradients_to_vector, parameters_to_vector, vector_to_parameters

def compute_gradient_vector(model, batch, device, label_flip: bool, weight_decay: float):
    model.zero_grad(set_to_none=True)
    x, y = batch
    x = x.to(device)
    y = y.to(device)
    
    if label_flip: 
        y = 9 - y

    loss = F.nll_loss(model(x), y)
    if weight_decay > 0:
        l2 = torch.zeros((), device=device)
        for p in model.parameters(): 
            l2 += torch.sum(p ** 2)
        loss = loss + weight_decay * l2
    loss.backward()
    
    return gradients_to_vector(model).detach()

@torch.no_grad()
def evaluate(model, test_loader, device):
    model.eval()
    total=0
    correct=0
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
    
        pred = model(x).argmax(dim=1)
        total += y.numel()
        correct += (pred==y).sum().item()
    
    model.train()
    
    return correct/total

def run_training(cfg: TrainConfig):
    set_seed(cfg.seed)
    device = device_from_arg(cfg.device)

    train_set,test_set = load_dataset(cfg.dataset)
    partitions = make_worker_partitions(train_set, cfg.n_workers, cfg.heterogeneity, 
                                        cfg.alpha, cfg.seed)
    
    f_true = cfg.f_true
    n_honest = cfg.n_workers - f_true
    
    honest_loaders = [InfiniteLoader(train_set, idxs, cfg.batch_size, cfg.seed+i) for i,idxs in enumerate(partitions[:n_honest])]
    adv_loaders = [InfiniteLoader(train_set, idxs, cfg.batch_size, cfg.seed+10000+i) for i,idxs in enumerate(partitions[n_honest:])]
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False)
    
    model = SmallMNISTCNN().to(device)
    theta = parameters_to_vector(model).to(device)
    
    honest_momenta = [torch.zeros_like(theta) for _ in range(n_honest)]
    adv_momenta = [torch.zeros_like(theta) for _ in range(f_true)]
    
    max_accuracy = 0.0
    final_accuracy = 0.0
    learning_curve = []
    clip_records = []
    f_arc = cfg.resolved_f_arc()
    
    aggregate_kwargs = dict(clipping=cfg.clipping, f_aggregator=cfg.f_true, 
                            f_arc=f_arc, static_c=cfg.static_c, use_nnm=cfg.use_nnm, 
                            mad_lambda=cfg.mad_lambda, iqr_lambda=cfg.iqr_lambda, 
                            gap_z=cfg.gap_z, min_clip_quantile=cfg.min_clip_quantile, 
                            cosine_floor=cfg.cosine_floor, cosine_softness=cfg.cosine_softness)
    desc = f'{cfg.dataset} {cfg.heterogeneity} {cfg.attack} clip={cfg.clipping} f={cfg.f_true} seed={cfg.seed}'
    
    for step in tqdm(range(1,cfg.steps + 1), desc=desc):
        vector_to_parameters(theta, model)
        
        honest_messages = []
        for i, loader in enumerate(honest_loaders):
            grad = compute_gradient_vector(model, loader.next(), device, False, cfg.weight_decay)
            honest_momenta[i] = (1.0 - cfg.beta) * grad + cfg.beta * honest_momenta[i]
            honest_messages.append(honest_momenta[i])
        honest_messages = torch.stack(honest_messages, dim=0)

        adv_label_flip_momenta = None
        if cfg.attack == 'label_flip':
            adv_msgs = []
            for i, loader in enumerate(adv_loaders):
                grad = compute_gradient_vector(model, loader.next(), device, 
                                               True, cfg.weight_decay)
                adv_momenta[i] = (1.0 - cfg.beta) * grad + cfg.beta * adv_momenta[i]
                adv_msgs.append(adv_momenta[i])
            
            adv_label_flip_momenta = torch.stack(adv_msgs, dim=0)
        
        byz_messages = build_byzantine_messages(cfg.attack, honest_messages, f_true, 
                                                aggregate_kwargs=aggregate_kwargs, 
                                                tau_grid=cfg.adaptive_attack_taus, 
                                                adv_momenta=adv_label_flip_momenta)
        all_messages = torch.cat([honest_messages, byz_messages], dim=0)
        aggregated, clip_info = robust_aggregate(all_messages, **aggregate_kwargs)
        
        theta = theta - cfg.lr * aggregated
        if step % cfg.eval_every == 0 or step == cfg.steps:
            vector_to_parameters(theta, model)
            acc = evaluate(model, test_loader, device)
            
            max_accuracy = max(max_accuracy, acc)
            final_accuracy = acc
            
            learning_curve.append({
                'step':step,
                'accuracy':acc,
                'max_accuracy_so_far':max_accuracy
            })
            
            clip_records.append({'step':step, **clip_info})
    
    result = asdict(cfg)
    result.update({
        'resolved_f_arc':f_arc,
        'max_accuracy':max_accuracy,
        'final_accuracy':final_accuracy
    })
    
    return result, learning_curve, clip_records
