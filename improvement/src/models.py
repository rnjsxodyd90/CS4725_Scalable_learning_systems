import torch.nn as nn
import torch.nn.functional as F


class SmallMNISTCNN(nn.Module):
    """
    CNN matching the ARC paper's reported MNIST/Fashion-MNIST model size.

    The paper text lists:
    C(20)-R-M-C(20)-R-M-L(500)-R-L(10)-S

    However, the reported parameter count is 431,080. That count only matches
    a second convolution with 50 output channels:

    C(20)-R-M-C(50)-R-M-L(500)-R-L(10)-S

    With 28x28 grayscale inputs:
    conv1: 1 -> 20, kernel 5x5: 28x28 -> 24x24 -> maxpool -> 12x12
    conv2: 20 -> 50, kernel 5x5: 12x12 -> 8x8 -> maxpool -> 4x4
    fc1: 50 * 4 * 4 -> 500
    fc2: 500 -> 10

    Total parameters: 431,080.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
        self.fc1 = nn.Linear(50 * 4 * 4, 500)
        self.fc2 = nn.Linear(500, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
