import torch
from numpy import float32
from torch import dtype, nn
from torch.nn import L1Loss, MSELoss

input=torch.tensor([1,2,3],dtype=torch.float)
target=torch.tensor([1,2,5],dtype=torch.float)
input=torch.reshape(input,(1,1,1,3))
target=torch.reshape(target,(1,1,1,3))
#默认为mean
loss=L1Loss()
result=loss(input,target)
#更改为sum()方式
loss_1=L1Loss(reduction='sum')
result1=loss_1(input,target)
print(result,result1)
#MSELoss function
lose_mse=MSELoss()
result2=lose_mse(input,target)
print(result2)
#
x=torch.tensor([0.1,0.2,0.3],dtype=torch.float)
y=torch.tensor([1])
x=torch.reshape(x,(1,3))
loss_ce=nn.CrossEntropyLoss()
result3=loss_ce(x,y)
print(result3)