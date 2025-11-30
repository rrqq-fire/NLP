#coding:utf8

import torch
import torch.nn as nn
import numpy as np

"""
numpy手动实现模拟一个线性层
"""

#搭建一个2层的神经网络模型
#每层都是线性层
class TorchModel(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2):
        super(TorchModel, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size1) #w：3 * 5
        self.layer2 = nn.Linear(hidden_size1, hidden_size2) # 5 * 2
#这个函数是 PyTorch 模型的一部分，它使用 PyTorch 的内置函数和自动求导机制来计算模型的前向传播。
# 这个函数的目的是利用 PyTorch 的优化和自动求导特性，方便地进行模型训练和推理。
# TorchModel 类继承自 nn.Module，是 PyTorch 框架的一部分，因此它的 forward 函数需要遵循 PyTorch 的规范。
    def forward(self, x):
        x = self.layer1(x)   #shape: (batch_size, input_size) -> (batch_size, hidden_size1) 
        y_pred = self.layer2(x) #shape: (batch_size, hidden_size1) -> (batch_size, hidden_size2) 
        return y_pred

#自定义模型
class DiyModel:
    #在构造函数内部，传入的参数被赋值给类的实例变量 self.w1、self.b1、self.w2、self.b2。
    # 这些实例变量存储了每一层的权重和偏置，可以在类的其他方法中使用。
    def __init__(self, w1, b1, w2, b2):
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
#这个函数是手动实现的，不依赖于 PyTorch 框架，只使用 NumPy 库。
# 它模拟了神经网络的前向传播过程，包括矩阵乘法和偏置加法。
# 这个函数的目的是提供一个不依赖于特定框架的模型实现，可以用来验证 PyTorch 模型的正确性，或者在不使用 PyTorch 的情况下进行推理。
    def forward(self, x):
        hidden = np.dot(x, self.w1.T) + self.b1 #1*5
        y_pred = np.dot(hidden, self.w2.T) + self.b2 #1*2
        return y_pred

#随便准备一个网络输入
x = np.array([[3.1, 1.3, 1.2],
              [2.1, 1.3, 13]])
#建立torch模型
torch_model = TorchModel(3, 5, 2)

#用Pytorch方法，w1b1w2b2全部输出
print(torch_model.state_dict())

print("-----------")
#打印模型权重，权重为随机初始化
#从 torch_model 的状态字典中获取键为 "layer1.weight" 的张量。
#将这个张量转换为一个 NumPy 数组
#state_dict()：这是 PyTorch 模型的一个方法，它返回一个包含模型中所有参数和缓存的字典（Python 字典）。
# 每个键（key）对应模型中的一个参数或缓存，每个值（value）是对应的张量（torch.Tensor）
torch_model_w1 = torch_model.state_dict()["layer1.weight"].numpy()
torch_model_b1 = torch_model.state_dict()["layer1.bias"].numpy()
torch_model_w2 = torch_model.state_dict()["layer2.weight"].numpy()
torch_model_b2 = torch_model.state_dict()["layer2.bias"].numpy()
print(torch_model_w1, "torch w1 权重")
print(torch_model_b1, "torch b1 权重")
print("-----------")
print(torch_model_w2, "torch w2 权重")
print(torch_model_b2, "torch b2 权重")
print("-----------")
#使用torch模型做预测
torch_x = torch.FloatTensor(x)
y_pred = torch_model.forward(torch_x)
print("torch模型预测结果：", y_pred)



# #把torch模型权重拿过来自己实现计算过程
diy_model = DiyModel(torch_model_w1, torch_model_b1, torch_model_w2, torch_model_b2)
# #用自己的模型来预测
y_pred_diy = diy_model.forward(np.array(x))
print("diy模型预测结果：", y_pred_diy)
