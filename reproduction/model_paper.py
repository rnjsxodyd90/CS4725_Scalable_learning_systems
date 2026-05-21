import torch
import torch.nn as nn
import torchvision
from torch.nn import functional as F
from torchinfo import summary

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5, padding=0, stride=1, bias=True)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5, padding=0, stride=1, bias=True)
        self.fc1 = nn.Linear(800, 500)
        self.fc2 = nn.Linear(500, 10)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.maxpool(self.relu(self.conv1(x)))
        x = self.maxpool(self.relu(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = self.relu(self.fc1(x))
        y = self.softmax(self.fc2(x))
        return y


if __name__ == "__main__":
    model = model()
    summary(model, input_size=(1, 1, 28, 28))
