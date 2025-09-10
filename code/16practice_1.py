from datetime import time
import time
import torch
import torchvision.datasets
from torch import nn
from torch.nn import Sequential, Conv3d, MaxPool2d, Flatten
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from modles import *
from torchvision.datasets import CIFAR10
#step2 准备数据集
train_data=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=True,transform=torchvision.transforms.ToTensor(),download=False)
test_data=CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=False,transform=torchvision.transforms.ToTensor(),download=False)

train_data_size=len(train_data)
test_data_size=len(test_data)
#利用dataloader加载数据集
train_dataloader=DataLoader(dataset=train_data,batch_size=64,shuffle=True)
test_dataloader=DataLoader(dataset=test_data,batch_size=64,shuffle=True)
#搭建神经网络
cifar10=mycifar10()
cifar10=cifar10.cuda()
#损失函数
loss_func=nn.CrossEntropyLoss()
loss_func=loss_func.cuda()
#优化器
learning_rate=0.01#=1e-2
optimizer=torch.optim.SGD(cifar10.parameters(),lr=learning_rate)
#设置训练网络的一些参数
total_train_step=0#记录测试次数
total_test_step=0#记录测试次数
epochs=20#设置训练轮数
#添加Tensorboard
writer=SummaryWriter('E:\\learn_pytorch\\logs')
star_time=time.time()
for epoch in range(epochs):
    print('epoch:',epoch+1)
    #进行训练
    for data in train_dataloader:
        imgs,target=data
        imgs=imgs.cuda()
        target=target.cuda()
        outputs=cifar10(imgs)
        outputs=outputs.cuda()
        loss=loss_func(outputs,target)
        writer.add_scalar('train_loss',loss,total_train_step)
        #优化器模型调优
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_step+=1
        writer.add_scalar('test_loss', loss, epoch + 1)
        # print('total_train_step:{},loss={}'.format(total_train_step,loss))
    #测试步骤
    total_test_loss=0
    total_test_acc=0    #正确率
    test_step=0
    with torch.no_grad():
        for data in test_dataloader:
            imgs,target=data
            imgs=imgs.cuda()
            outputs=cifar10(imgs)
            outputs=outputs.cuda()
            target=target.cuda()
            loss=loss_func(outputs,target)
            total_test_loss+=loss.item()
            test_step+=64
            acc=(outputs.argmax(1)==target).sum()
            total_test_acc=total_test_acc+acc.item()
    writer.add_scalar('test_loss', loss, epoch + 1)
    print('第{}轮，损失：{}，正确率：{}'.format(epoch+1,total_test_loss,total_test_acc/test_step))
#保存模型
end_time=time.time()
print('runningtime:',end_time-star_time)
torch.save(cifar10.state_dict(),'cifar10.pth')
writer.close()
#张量都要在同一个设备上