import torch
import torchvision
from torch import nn
from torchvision.models import vgg16
#导入数据
dataset=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=False,transform=torchvision.transforms.ToTensor(),download=False)
dataloader=torch.utils.data.DataLoader(dataset=dataset,batch_size=64,shuffle=True)
#创建vgg16网络模型
vgg16=vgg16(pretrained=False)#无预训练
# vgg16_true=vgg16(pretrained=True) #有预训练
print(vgg16)  #可以查看模型中的层级
#新增层级操作
vgg16.classifier.add_module('add linear',nn.Linear(1000,10))
#修改层级操作
vgg16.classifier[6]=nn.Linear(4096,10)
