from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

img=Image.open("../dataset/hymenoptera_data/train/ants/0013035.jpg")
writer=SummaryWriter('../logs')
#ToTensor类的使用：将图片转化成tensor数据类型
trans_Totensor=transforms.ToTensor()
tensor_img=trans_Totensor(img)
print(type(tensor_img))
writer.add_image('img_Totensor',tensor_img,0)

#Normalize类的使用，正则化，不支持PIL型数据
trans_norm=transforms.Normalize(mean=[0.5, 0.5, 0.5],std=[0.5, 0.5, 0.5])
img_norm=trans_norm(tensor_img)
print(type(img_norm))
writer.add_image('img_normalize',img_norm,1)

#Resize类的使用，进行缩放
trans_resize=transforms.Resize((512,512))
img_res=trans_resize(img)
img_res=trans_Totensor(img_res)
writer.add_image('img_resize',img_res,0)

#TransformCompose类的使用，将几种Transform操作结合起来，前一个的输出与后一个匹配
trans_compose=transforms.Compose([trans_Totensor,trans_resize,trans_norm])
img_2=Image.open('../dataset/hymenoptera_data/train/bees/16838648_415acd9e3f.jpg')
# print(type(img_2))
img_2_totensor=trans_compose(img_2)
writer.add_image('transCompose',img_2_totensor,0)

#RandomCrop类的使用，随机选取一个位置裁剪图片
trans_random=transforms.RandomCrop((214,214))
trans_compose2=transforms.Compose([trans_Totensor,trans_random])
for i in range(10):
    img_crop=trans_compose2(img_2)
    writer.add_image('img_random_crop',img_crop,i)
writer.close()
