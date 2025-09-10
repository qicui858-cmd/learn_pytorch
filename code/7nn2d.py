import torch
import torchvision
from torch.nn import Conv2d
from torch.utils.tensorboard import SummaryWriter
dataset=torchvision.datasets.CIFAR10('../dataset/dataset', train=False, transform=torchvision.transforms.ToTensor(), download=False)
dataloader=torch.utils.data.DataLoader(dataset,batch_size=64,shuffle=True)
class Mynn(torch.nn.Module):
    def __init__(self):
        super(Mynn,self).__init__()
        self.conv1=Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)    #conv1:conv2d(3,6,kernal_size=(3,3),stride=(1,1))

    def forward(self,x):
        x=self.conv1(x)
        return x
mynn=Mynn()
print(mynn)
writer=SummaryWriter('../logs')
step=0
for data in dataloader:
    imgs,labels=data
    output=mynn(imgs)
    output=torch.reshape(output,(-1,3,30,30))   #tensorboard只能输入三通道张量，所以这里要重构为3通道，batch改为-1自动计算
    writer.add_images('input',imgs,step)
    writer.add_images('output',output,step)
    step+=1
writer.close()