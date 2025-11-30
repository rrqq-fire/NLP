#coding:utf8

import torch
import torch.nn as nn
import numpy as np


"""
手动实现简单的神经网络
使用pytorch实现RNN
手动实现RNN
对比
"""
# ！！！RNN层的输出维度是 (batch_size, sequence_length, hidden_size)
class TorchRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(TorchRNN, self).__init__()
        self.layer = nn.RNN(input_size, hidden_size, bias=False, batch_first=True) #input_size如果是再embedding后面，就是embedding的维度；batch_first会使第一维就是batch_size

    def forward(self, x):
        return self.layer(x)

#自定义RNN模型
class DiyModel:
    def __init__(self, w_ih, w_hh, hidden_size):
        self.w_ih = w_ih #U
        self.w_hh = w_hh #W
        self.hidden_size = hidden_size

    def forward(self, x):
        #在每个时间步 t，ht 被更新为新的隐藏状态 ht_next，这是通过以下步骤完成的：
# ux 是当前时间步的输入 xt 与输入到隐藏层的权重矩阵 w_ih 的点积。
# wh 是当前隐藏状态 ht 与隐藏层到隐藏层的权重矩阵 w_hh 的点积。
        # ht_next 是 ux 和 wh 的和，然后通过 tanh 激活函数进行非线性变换。
        ht = np.zeros((self.hidden_size))
        output = []
        for xt in x:
            ux = np.dot(self.w_ih, xt)
            wh = np.dot(self.w_hh, ht)
            ht_next = np.tanh(ux + wh)
            output.append(ht_next)
            ht = ht_next
        return np.array(output), ht


x = np.array([[1, 2, 3],
              [3, 4, 5],
              [5, 6, 7]])  #网络输入

#torch实验
hidden_size = 4 #自己定义的
torch_model = TorchRNN(3, hidden_size)

# print(torch_model.state_dict())
#在PyTorch的nn.RNN模块中，weight_ih代表输入到隐藏层的权重矩阵，而weight_hh代表隐藏层到隐藏层的权重矩阵。
# l0表示这是第一层（RNN可以有多层，但在这个例子中只有一个）。
w_ih = torch_model.state_dict()["layer.weight_ih_l0"]
w_hh = torch_model.state_dict()["layer.weight_hh_l0"]
print(w_ih, w_ih.shape)
print(w_hh, w_hh.shape)
#
torch_x = torch.FloatTensor([x])
output, h = torch_model.forward(torch_x)
print(h)
print(output.detach().numpy(), "torch模型预测结果")
print(h.detach().numpy(), "torch模型预测隐含层结果")
print("---------------")
diy_model = DiyModel(w_ih, w_hh, hidden_size)
output, h = diy_model.forward(x)
print(output, "diy模型预测结果") #3*h
print(h, "diy模型预测隐含层结果") #最后一个h，output的最后一维
