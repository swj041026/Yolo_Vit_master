import torch.nn as nn


class SelectIndex(nn.Module):
    def __init__(self, index, ch_out=None):
        super(SelectIndex, self).__init__()
        self.index = index

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            return x[self.index]
        return x