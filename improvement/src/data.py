from typing import List
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

def load_dataset(name: str, root: str = './data'):
    name = name.lower()
    mnist_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    fashion_transform = transforms.Compose([transforms.Lambda(lambda img: TF.hflip(img)), transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    
    if name == 'mnist':
        return datasets.MNIST(root, train=True, download=True, transform=mnist_transform), datasets.MNIST(root, train=False, download=True, transform=mnist_transform)
    if name == 'fashion_mnist':
        return datasets.FashionMNIST(root, train=True, download=True, transform=fashion_transform), datasets.FashionMNIST(root, train=False, download=True, transform=fashion_transform)
    if name == 'kmnist':
        return datasets.KMNIST(root, train=True, download=True, transform=mnist_transform), datasets.KMNIST(root, train=False, download=True, transform=mnist_transform)
    
    raise ValueError(f'Unknown dataset: {name}')

def get_labels(dataset) -> np.ndarray:
    targets = dataset.targets
    return targets.cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)

def dirichlet_partition(labels, num_workers: int, alpha: float, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1

    worker_indices = [[] for _ in range(num_workers)]
    for cls in range(num_classes):
        cls_indices = np.where(labels==cls)[0]
        rng.shuffle(cls_indices)

        proportions = rng.dirichlet(alpha * np.ones(num_workers))
        proportions = proportions / proportions.sum()
        cuts = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
        
        for worker_id, split in enumerate(np.split(cls_indices, cuts)):
            worker_indices[worker_id].extend(split.tolist())
    
    for idxs in worker_indices: 
        rng.shuffle(idxs)
    
    return worker_indices

def extreme_label_partition(labels, num_workers: int, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    sorted_indices = np.argsort(np.asarray(labels))
    
    splits = np.array_split(sorted_indices, num_workers)
    out = []
    for split in splits:
        s = split.tolist()
        rng.shuffle(s)
        out.append(s)
    
    return out

def make_worker_partitions(dataset, num_workers: int, heterogeneity: str, 
                           alpha: float, seed: int):
    labels = get_labels(dataset)
    if heterogeneity == 'extreme': 
        return extreme_label_partition(labels, num_workers, seed)
    if heterogeneity in {'moderate','high'}: 
        return dirichlet_partition(labels, num_workers, alpha, seed)
    
    raise ValueError(f'Unknown heterogeneity regime: {heterogeneity}')

class InfiniteLoader:
    def __init__(self, dataset, indices, batch_size: int, seed: int):
        if len(indices) < batch_size: 
            raise ValueError(f'Worker has only {len(indices)} examples, fewer than batch_size={batch_size}.')
        
        g = torch.Generator()
        g.manual_seed(seed)
        
        self.loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, 
                               shuffle=True, drop_last=True, generator=g)
        self.iterator = iter(self.loader)
    
    def next(self):
        try: 
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)
