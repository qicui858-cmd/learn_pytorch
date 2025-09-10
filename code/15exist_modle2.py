import torch
from torch import nn
from  torchvision.models import vgg16
myvgg=vgg16(pretrained=False)   #创建vgg对象
# 保存方式1：
torch.save(myvgg,'vgg16_method1.pth')
# 保存方式2：
torch.save(myvgg.state_dict(),'vgg16_method2.pth')
#加载模型方式1：
modle1=torch.load('vgg16_method1.pth',weights_only=False)
print(modle1)
#加载模型方式2：
model2=torch.load('vgg16_method2.pth',weight_only=False)
print(model2)#输出字典方式
myvgg=vgg16(pretrained=False)   #重新创建一个vgg对象
myvgg.load.state_dict(torch.load('vgg_method2.pth')) #将参数填充新建的vgg框架中
#方式2相当于把模型训练的参数保存下来，调用的时候再新建一个模型框架，将模型参数填充到新的模型中。只保存参数降低了所需空间
