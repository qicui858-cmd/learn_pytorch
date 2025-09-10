import torch
from torch import nn
from torch.nn import Sequential, Conv2d, MaxPool2d, Flatten


class mycifar10(nn.Module):
    def __init__(self):
        super(mycifar10, self).__init__()
        self.module1=Sequential(        #除了使用Sequential来搭建一系列网络，比定义self类属性要简洁
            Conv2d(in_channels=3,out_channels=32,kernel_size=(5,5),stride=1,padding=2),
            nn.MaxPool2d(kernel_size=(2,2)),
            Conv2d(in_channels=32,out_channels=32,kernel_size=(5,5),stride=1,padding=2),
            MaxPool2d(kernel_size=(2,2)),
            Conv2d(in_channels=32,out_channels=64,kernel_size=(5,5),stride=1,padding=2),
            MaxPool2d(kernel_size=(2,2)),
            Flatten(),
            nn.Linear(in_features=1024,out_features=64),
            nn.Linear(in_features=64,out_features=10)
        )
    def forward(self, input):
        output = self.module1(input)
        return output

if __name__=='__main__':
    model = mycifar10()
    input=torch.ones((64,3,32,32))
    output=model(input)
    print(output.shape)
