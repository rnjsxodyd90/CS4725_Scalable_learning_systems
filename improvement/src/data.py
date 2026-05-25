from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF


def load_dataset(name: str, root: str = "./data"):
    """
    Downloads data automatically through torchvision.

    Supported:
    - mnist
    - fashion_mnist
    - kmnist
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Same normalization constants are commonly used for MNIST-like grayscale data.
        # For a strict reproduction, match the original authors' preprocessing exactly.
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    fashion_transform = transforms.Compose([
        transforms.Lambda(lambda x: TF.hflip(x)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    name = name.lower()

    if name == "mnist":
        train = datasets.MNIST(root, train=True, download=True, transform=transform)
        test = datasets.MNIST(root, train=False, download=True, transform=transform)
    elif name == "fashion_mnist":
        train = datasets.FashionMNIST(root, train=True, download=True, transform=fashion_transform)
        test = datasets.FashionMNIST(root, train=False, download=True, transform=fashion_transform)
    elif name == "kmnist":
        train = datasets.KMNIST(root, train=True, download=True, transform=transform)
        test = datasets.KMNIST(root, train=False, download=True, transform=transform)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return train, test


def get_labels(dataset) -> np.ndarray:
    targets = dataset.targets
    if isinstance(targets, torch.Tensor):
        return targets.cpu().numpy()
    return np.asarray(targets)


def dirichlet_partition(labels, num_workers: int, alpha: float, seed: int) -> List[List[int]]:
    """
    Label-skew non-IID split using class-wise Dirichlet proportions.

    alpha = 1.0: moderate heterogeneity.
    alpha = 0.1: high heterogeneity.
    smaller alpha => stronger label imbalance.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    worker_indices = [[] for _ in range(num_workers)]

    for cls in range(num_classes):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)

        proportions = rng.dirichlet(alpha * np.ones(num_workers))

        # Avoid pathological empty domination by normalizing after clipping small values.
        proportions = proportions / proportions.sum()

        cuts = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
        splits = np.split(cls_indices, cuts)

        for worker_id, split in enumerate(splits):
            worker_indices[worker_id].extend(split.tolist())

    for idxs in worker_indices:
        rng.shuffle(idxs)

    return worker_indices


def extreme_label_partition(labels, num_workers: int, seed: int) -> List[List[int]]:
    """
    Extreme heterogeneity: sort examples by class label and split sequentially.
    Each worker receives mostly one or two classes.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    sorted_indices = np.argsort(labels)
    splits = np.array_split(sorted_indices, num_workers)

    worker_indices = []
    for split in splits:
        split = split.tolist()
        rng.shuffle(split)
        worker_indices.append(split)

    return worker_indices


def make_worker_partitions(dataset, num_workers: int, heterogeneity: str, alpha: float, seed: int):
    labels = get_labels(dataset)

    if heterogeneity == "extreme":
        return extreme_label_partition(labels, num_workers, seed)

    if heterogeneity in {"moderate", "high"}:
        return dirichlet_partition(labels, num_workers, alpha, seed)

    raise ValueError(f"Unknown heterogeneity regime: {heterogeneity}")


class InfiniteLoader:
    def __init__(self, dataset, indices, batch_size: int, seed: int):
        if len(indices) < batch_size:
            raise ValueError(
                f"Worker has only {len(indices)} examples, fewer than batch_size={batch_size}. "
                "Use a smaller batch size or less extreme partition."
            )

        generator = torch.Generator()
        generator.manual_seed(seed)

        self.loader = DataLoader(
            Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            generator=generator,
        )
        self.iterator = iter(self.loader)

    def next(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)
