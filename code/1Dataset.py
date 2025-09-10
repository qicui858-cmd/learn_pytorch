from torch.utils.data import Dataset
from PIL import Image
import os
class MyDataset(Dataset):
    def __init__(self,root_dir,label_dir):
        self.root_dir = root_dir    #根目录
        self.label_dir = label_dir  #标签，下一级目录
        self.path=os.path.join(self.root_dir,self.label_dir);   #绝对路径
        self.img_list=os.listdir(self.path)     #每个图片的文件名称
    def __getitem__(self, index):
        img_name=self.img_list[index]   #根据index取出对应的image名称
        img_item_path=os.path.join(self.path,img_name) #该image的绝对路径
        img=Image.open(img_item_path)   #这里是使用open函数返回了一个imge对象
        label=self.label_dir
        return img,label
    def __len__(self):
        return len(self.img_list) #数据集的长度

root_dir= '/dataset/hymenoptera_data/train'
ants_label_dir='ants'
bees_label_dir='bees'
ants_dataset=MyDataset(root_dir,ants_label_dir)     #生成蚂蚁数据集
bees_dataset=MyDataset(root_dir,bees_label_dir)     #生成蜜蜂数据集
img,label=ants_dataset[0]
print(img.size)     #img是一个图片对象，有许多属性如size、shape等
len(ants_dataset)   #返回ants的长度
train_dataset=ants_dataset+bees_dataset     #形成综合数据集
len(train_dataset) #综合数据集长度     #获取第0个
print(img.size)     #img是一个图片对象，有许多属性如size、shape等
len(ants_dataset)   #返回ants的长度
train_dataset=ants_dataset+bees_dataset     #形成综合数据集
len(train_dataset) #综合数据集长度