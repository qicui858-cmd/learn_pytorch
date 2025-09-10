import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
tran_totensor=transforms.ToTensor()
dataset_transform=transforms.Compose([tran_totensor])
writer=SummaryWriter('../logs')
#初次下载使用download=True，再次使用将参数改为False，设置好对应py文件所在的文件夹目录。
train_set=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=True,transform=dataset_transform,download=False)
test_set=torchvision.datasets.CIFAR10(root='E:\\learn_pytorch\\dataset\\dataset',train=False,transform=dataset_transform,download=False)
test_loader=DataLoader(dataset=test_set,batch_size=4,shuffle=True,num_workers=0,drop_last=False)
step=0
for epoch in range(2):
    for data in test_loader:
        imgs,targets=data
        writer.add_images('Epoch:{}'.format(epoch),imgs,step)
        step+=1
writer.close()