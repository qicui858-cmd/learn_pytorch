import torch
from torch import nn
import torch.nn.functional as F

class mynn(nn.Module):
    def __init__(self):
        super(mynn, self).__init__()

    def forward(self, input):
        output = input+1
        return output

Mynn = mynn()
x=torch.tensor(2)
output=Mynn(x)
print(output)

input=torch.tensor([[1,2,0,3,1],
                    [0,1,2,3,1],
                    [1,2,1,0,0],
                    [5,2,3,1,1],
                    [2,1,0,1,1]])
kernal=torch.tensor([[1,2,1],
                     [0,1,0],
                     [2,1,0]])

input=torch.reshape(input,(1,1,5,5))
kernal=torch.reshape(kernal,(1,1,3,3))
output=F.conv2d(input,kernal,stride=1,padding=1)

