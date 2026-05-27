import torch.nn as nn
import torch.nn.functional as F

class SmallMNISTCNN(nn.Module):
    """
    Corrected ARC MNIST/Fashion-MNIST CNN: C(20)-R-M-C(50)-R-M-L(500)-R-L(10)-S.
    This gives the reported 431,080 parameters.
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
        self.fc1 = nn.Linear(50 * 4 * 4, 500)
        self.fc2 = nn.Linear(500, num_classes)
    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = x.flatten(1); x = F.relu(self.fc1(x)); x = self.fc2(x)
        return F.log_softmax(x, dim=1)
