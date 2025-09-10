import torch
import torchvision.datasets
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

input=(torch.tensor([[1,-0.5],
                    [-1,3]]))
input=torch.reshape(input,(-1,1,2,2))

class Mysigmod(nn.Module):
    def __init__(self):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
    def forward(self, input):
        output = self.sigmoid(input)
        return output
class Myrelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
    def forward(self, input):
       output = self.relu(input)
       return output
#使用张量数据进行测试
mynn=Myrelu()
output=mynn.forward(input)
print(output.shape)
#使用图片数据进行测试，改为sigmoid函数
mynn2=Mysigmod()
dataset=torchvision.datasets.CIFAR10('E:\\learn_pytorch\\dataset\\dataset', train=False, transform=torchvision.transforms.ToTensor(), download=False)
writer=SummaryWriter('../sigmod')
dataloader=DataLoader(dataset=dataset,batch_size=64,shuffle=True)
step=0
for data in dataloader:
    imgs,targets=data
    writer.add_images('input',imgs,global_step=step)
    output=mynn2(imgs)
    writer.add_images('output',output,global_step=step)
    step+=1
    if step>4:
        break
writer.close()

