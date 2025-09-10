import torch
import torchvision
from torch import nn
from torch.nn import MaxPool2d
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import ToTensor
#使用张量演示
input=torch.tensor([[1,2,0,3,1],
                    [0,1,2,3,1],
                    [1,2,1,0,0],
                    [5,2,3,1,1],
                    [2,1,0,1,1]])
input=torch.reshape(input,(-1,1,5,5))
class Mynn(nn.Module):
    def __init__(self):
        super(Mynn,self).__init__()
        self.maxpool=MaxPool2d(kernel_size=3,ceil_mode=True)
    def forward(self,input):
        output=self.maxpool(input)
        return output
mynn=Mynn()
output=mynn.forward(input)
print(output)
#使用图片方式演示
dataset=torchvision.datasets.CIFAR10(root='../dataset/dataset',train=False,transform=ToTensor(),download=False)
dataloader=DataLoader(dataset=dataset,batch_size=64,shuffle=True)
writer=SummaryWriter('../logs')
step=0
for data in dataloader:
    imgs,targets=data
    writer.add_images('input',imgs,step)
    output=mynn.forward(imgs)
    writer.add_images('output',output,step)
    step+=1
writer.close()
