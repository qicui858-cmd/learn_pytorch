import torch
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np
#Example1:图像写入
writer = SummaryWriter("../logs")      #创建一个总结日志写入对象，‘logs’为指定的文件名
img_path= '../dataset/hymenoptera_data/train/ants/0013035.jpg'
img_PIL=Image.open(img_path)    #使用Image打开文件
img_array=np.array(img_PIL)     #使用numpy转换为数组
print(type(img_array))
print(img_array.shape)      #调试专用
writer.add_image('test', img_array, 0,dataformats='HWC')    #图片写入
writer.close()      #一定要关闭，不然不会显示
#Example2:绘制图像
writer_1=SummaryWriter(log_dir='../logs/1')
#y=2x
for i in range(100):
     writer_1.add_scalar('y=3x',3*i,i)
writer_1.close()
