import torch
import torch.nn as nn


def parameters_to_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().view(-1) for p in model.parameters()])


def vector_to_parameters(vec: torch.Tensor, model: nn.Module) -> None:
    pointer = 0
    with torch.no_grad():
        for p in model.parameters():
            numel = p.numel()
            p.copy_(vec[pointer:pointer + numel].view_as(p))
            pointer += numel


def gradients_to_vector(model: nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        if p.grad is None:
            grads.append(torch.zeros_like(p).view(-1))
        else:
            grads.append(p.grad.detach().view(-1))
    return torch.cat(grads)
