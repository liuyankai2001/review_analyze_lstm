import torch
from torch import nn
from torch import optim


def train():
    # 选择设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pass

if __name__ == '__main__':
    train()