import torch
import torchvision.datasets
from torch import nn
from torch.utils.data import DataLoader

dataset=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset', train=False, download=True, transform=torchvision.transforms.ToTensor())
dataloader=DataLoader(dataset,batch_size=64,drop_last=True)
class Mynn(nn.Module):
    def __init__(self):
        super(Mynn,self).__init__()
        self.linear = nn.Linear(196608,10)
    def forward(self,input):
        output = self.linear(input)
        return output
mynn=Mynn()
for data in dataloader:
    imgs,targets=data
    # input=torch.reshape(imgs,(1,1,1,-1))
    input=torch.flatten(imgs)    #将图片数据展为一维数据
    output=mynn(input)
    print(output.shape)



