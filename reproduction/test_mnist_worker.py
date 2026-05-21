import numpy as np
import torch
import torch.nn as nn
import torchvision
from model_paper import model
from torch.nn import functional as F
from torch.optim import SGD
from torch.utils.data.dataloader import DataLoader

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# seeding
torch.manual_seed(26)
generator = torch.Generator().manual_seed(26)

# Dataset
mnist = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=torchvision.transforms.functional.pil_to_tensor,
)
train, test = torch.utils.data.random_split(mnist, [0.90, 0.1], generator=generator)
train_loader = DataLoader(train, batch_size=25, shuffle=True)
test_loader = DataLoader(test, batch_size=250, shuffle=True)


model = model().to(device)
loss_function = nn.NLLLoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.00001, momentum=0.9, weight_decay=10e-4
)

for epoch in range(10):
    train_data = iter(train_loader)
    test_data = iter(test_loader)
    for step in range(2150):
        optimizer.zero_grad()
        x, y = next(train_data)
        pred = model(x.to(torch.float).to(device))
        loss = loss_function(pred, y.to(device))
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            x, y = next(test_data)
            pred = model(x.to(torch.float).to(device))
            val_loss = loss_function(pred, y.to(device))
            values, ind = torch.max(pred, dim=1)
            correct = np.sum((torch.eq(ind.to("cpu"), y.to("cpu")).numpy()))
            print((correct / 250) * 100)
            print(val_loss)
