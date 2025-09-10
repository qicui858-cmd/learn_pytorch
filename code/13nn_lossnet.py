import torch
import torchvision
from torch import nn
from torch.nn import Sequential, Conv2d, MaxPool2d, Flatten
from numpy import float32
from torch import dtype
from torch.nn import L1Loss, MSELoss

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
loss_ce=nn.CrossEntropyLoss()
dataset=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=False,transform=torchvision.transforms.ToTensor(),download=False)
dataloader = torch.utils.data.DataLoader(dataset=dataset,batch_size=64,shuffle=True,drop_last=True)
Mycifar10=mycifar10()
optimizer=torch.optim.SGD(params=Mycifar10.parameters(),lr=0.01)
for epoch in range(10):
    running_loss=0.0
    for data in dataloader:
        imgs,targets=data
        output=Mycifar10(imgs)
        result_loss=loss_ce(output,targets)
        optimizer.zero_grad()
        result_loss.backward()
        optimizer.step()
        running_loss=result_loss+running_loss
    print(running_loss)
