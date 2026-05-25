from dataclasses import asdict

import pandas as pd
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

    output = model(x)
    loss = F.nll_loss(output, y)

    if weight_decay > 0:
        l2 = torch.zeros((), device=device)
        for p in model.parameters():
            l2 = l2 + torch.sum(p ** 2)
        loss = loss + weight_decay * l2

    loss.backward()
    return gradients_to_vector(model).detach()


@torch.no_grad()
def evaluate(model, test_loader, device) -> float:
    model.eval()
    total = 0
    correct = 0

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x).argmax(dim=1)
        total += y.numel()
        correct += (pred == y).sum().item()

    model.train()
    return correct / total


def run_training(cfg: TrainConfig):
    """
    Runs one federated Byzantine training configuration.

    Honest workers:
    - compute stochastic gradients on local data
    - update local momentum m_i = beta * m_i + g_i
    - send m_i to server

    Byzantine workers:
    - submit attack-specific messages

    Server:
    - clips messages using none/static/ARC
    - optionally applies NNM
    - applies coordinate-wise trimmed mean
    - updates global model using aggregated message
    """
    set_seed(cfg.seed)
    device = device_from_arg(cfg.device)

    train_set, test_set = load_dataset(cfg.dataset)
    partitions = make_worker_partitions(
        train_set,
        num_workers=cfg.n_workers,
        heterogeneity=cfg.heterogeneity,
        alpha=cfg.alpha,
        seed=cfg.seed,
    )

    f_true = cfg.f_true
    n_honest = cfg.n_workers - f_true

    honest_partitions = partitions[:n_honest]
    adv_partitions = partitions[n_honest:]

    honest_loaders = [
        InfiniteLoader(train_set, idxs, cfg.batch_size, seed=cfg.seed + i)
        for i, idxs in enumerate(honest_partitions)
    ]

    adv_loaders = [
        InfiniteLoader(train_set, idxs, cfg.batch_size, seed=cfg.seed + 10000 + i)
        for i, idxs in enumerate(adv_partitions)
    ]

    test_loader = DataLoader(test_set, batch_size=512, shuffle=False)

    model = SmallMNISTCNN().to(device)
    theta = parameters_to_vector(model).to(device)

    # Momentum is per worker, because the paper's distributed SGD variant sends momentum-like messages.
    honest_momenta = [torch.zeros_like(theta) for _ in range(n_honest)]
    adv_momenta = [torch.zeros_like(theta) for _ in range(f_true)]

    max_accuracy = 0.0
    final_accuracy = 0.0
    learning_curve = []

    f_arc = cfg.resolved_f_arc()
    f_aggregator = cfg.resolved_f_aggregator()

    aggregate_kwargs = dict(
        clipping=cfg.clipping,
        f_aggregator=f_aggregator,
        f_arc=f_arc,
        static_c=cfg.static_c,
        use_nnm=cfg.use_nnm,
    )

    desc = (
        f"{cfg.dataset} {cfg.heterogeneity} {cfg.attack} "
        f"clip={cfg.clipping} f_true={cfg.f_true} f_arc={f_arc} seed={cfg.seed}"
    )

    for step in tqdm(range(1, cfg.steps + 1), desc=desc):
        vector_to_parameters(theta, model)

        honest_messages = []
        for i, loader in enumerate(honest_loaders):
            grad = compute_gradient_vector(
                model,
                loader.next(),
                device=device,
                label_flip=False,
                weight_decay=cfg.weight_decay,
            )
            honest_momenta[i] = (1 - cfg.beta) * grad + cfg.beta * honest_momenta[i]
            honest_messages.append(honest_momenta[i])

        honest_messages = torch.stack(honest_messages, dim=0)

        adv_label_flip_momenta = None
        if cfg.attack == "label_flip":
            adv_msgs = []
            for i, loader in enumerate(adv_loaders):
                grad = compute_gradient_vector(
                    model,
                    loader.next(),
                    device=device,
                    label_flip=True,
                    weight_decay=cfg.weight_decay,
                )
                adv_momenta[i] = cfg.beta * adv_momenta[i] + grad
                adv_msgs.append(adv_momenta[i])
            adv_label_flip_momenta = torch.stack(adv_msgs, dim=0)

        byz_messages = build_byzantine_messages(
            attack=cfg.attack,
            honest_messages=honest_messages,
            f_true=f_true,
            aggregate_kwargs=aggregate_kwargs,
            tau_grid=cfg.adaptive_attack_taus,
            adv_momenta=adv_label_flip_momenta,
        )

        all_messages = torch.cat([honest_messages, byz_messages], dim=0)

        aggregated = robust_aggregate(all_messages, **aggregate_kwargs)

        theta = theta - cfg.lr * aggregated

        if step % cfg.eval_every == 0 or step == cfg.steps:
            vector_to_parameters(theta, model)
            acc = evaluate(model, test_loader, device)
            max_accuracy = max(max_accuracy, acc)
            final_accuracy = acc
            learning_curve.append({
                "step": step,
                "accuracy": acc,
                "max_accuracy_so_far": max_accuracy,
            })

    result = asdict(cfg)
    result.update({
        "resolved_f_arc": f_arc,
        "resolved_f_aggregator": f_aggregator,
        "max_accuracy": max_accuracy,
        "final_accuracy": final_accuracy,
    })

    return result, learning_curve
