"""Minimal AdderNet demo: forward / backward / a few optimizer steps."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from adder2d import Adder2d  # noqa: E402


class TinyAdderNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Adder2d(3, 32, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.l2 = Adder2d(32, 16, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.l1(x)))
        x = torch.relu(self.bn2(self.l2(x)))
        x = x.mean(dim=(2, 3))
        return self.fc(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyAdderNet().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    x = torch.randn(32, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (32,), device=dev)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(5):
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        print(f"step {step}: loss {loss.item():.4f}")
