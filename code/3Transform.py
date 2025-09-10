from torchvision import transforms
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

img_path= '../dataset/hymenoptera_data/train/ants/0013035.jpg'
img = Image.open(img_path)
#Tensor数据类型
writer=SummaryWriter('../logs')
tensor_trans=transforms.ToTensor()
tensor_img=tensor_trans(img)
writer.add_image('Tensor Image', tensor_img,0)  #上一p将图片用numpy转换成了ARRAY的形式，这里是将图片
# 转化为了Tensor格式，两种格式都可以放入add_image参数中，只不过array格式还需要添加data formats参数
writer.close()
# print(tensor_img)
