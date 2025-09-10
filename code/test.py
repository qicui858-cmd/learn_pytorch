import torchvision
from PIL import Image
from torchvision.transforms import transforms
from modles import *
img_path='../imgs/img.png'
img=Image.open(img_path)
img=img.convert('RGB')
transform=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor()])
img=transform(img)
mymodel=mycifar10()
mymodel.load_state_dict(torch.load('cifar10.pth'))
mymodel.eval()
img=torch.reshape(img,(1,3,32,32))
with torch.no_grad():
    output=mymodel(img)
index= (output.argmax(1)).item()
target_list=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
print(output)
print(target_list[index])


