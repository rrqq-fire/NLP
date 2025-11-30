import torch
import torch.nn as nn
import numpy as np

'''
手动实现交叉熵的计算
'''

#使用torch计算交叉熵
ce_loss = nn.CrossEntropyLoss()
#假设有3个样本，每个都在做3分类
pred = torch.FloatTensor([[0.3, 0.1, 0.3],
                          [0.9, 0.2, 0.9],
                          [0.5, 0.4, 0.2]]) #n*class_num
#正确的类别分别为1,2,0
target = torch.LongTensor([1,2,0])     #n


loss = ce_loss(pred, target)
print(loss, "torch输出交叉熵")


#实现softmax函数,见kimi“手动实现交叉熵计算过程”
def softmax(matrix):
    return np.exp(matrix) / np.sum(np.exp(matrix), axis=1, keepdims=True) #keepdims=True：这个参数保持了求和后的结果与原始矩阵相同的维度。
#如果你想要对一个数组中的每个元素都进行指数运算，你需要使用 NumPy 库，因为 math.exp 只能处理单个数值，而不是数组。NumPy 的 np.exp 函数可以处理数组，对数组中的每个元素都进行指数运算。

#验证softmax函数
print(torch.softmax(pred, dim=1))#dim=1 指定了沿着张量的哪个维度应用 softmax 函数。
## 在这里，dim=1 表示沿着每一行（横轴）应用 softmax，因为每一行代表一个样本对于所有类别的预测值。
print(softmax(pred.numpy()))#这行代码首先将 PyTorch 张量 pred 转换为 NumPy 数组，使用 pred.numpy()。
#然后，它使用手动实现的 softmax 函数计算这个 NumPy 数组的 softmax 值。
#NumPy 数组可以是一维的（向量），二维的（矩阵），或者更高维度的。

#将输入转化为onehot矩阵
# target = [0, 1, 2]
# shape = (3, 3)  # 3个样本，每个样本3个类别
# one_hot_target = to_one_hot(target, shape)
# 执行后，one_hot_target 将是：
#
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]
def to_one_hot(target, shape):
    one_hot_target = np.zeros(shape)
    for i, t in enumerate(target):
        one_hot_target[i][t] = 1
    return one_hot_target

#手动实现交叉熵
# 在二维数组或矩阵中，每一行通常代表一个独立的数据点，也就是一个样本。在你的代码中，pred 是一个二维张量（或数组），它的每一行包含了一个样本对于所有类别的预测概率。
#
# 例如，如果 pred 张量的形状是 [3, 5]，这意味着：
#
# 3 表示 batch_size，即这个批次中有3个样本。
# 5 表示 class_num，即有5个类别。
# pred 张量可以这样理解：
#
# [[prob1_class1, prob1_class2, prob1_class3, prob1_class4, prob1_class5],
#  [prob2_class1, prob2_class2, prob2_class3, prob2_class4, prob2_class5],
#  [prob3_class1, prob3_class2, prob3_class3, prob3_class4, prob3_class5]]
# 在这个例子中：
#
# 第一行 [prob1_class1, ..., prob1_class5] 代表第一个样本对于5个类别的预测概率。
# 第二行 [prob2_class1, ..., prob2_class5] 代表第二个样本对于5个类别的预测概率。
# 第三行 [prob3_class1, ..., prob3_class5] 代表第三个样本对于5个类别的预测概率。
# 因此，当我们说“每一行就是一个样本”时，我们的意思是每一行包含了一个样本的所有相关信息（在这个上下文中，是该样本对于每个类别的预测概率）。batch_size 就是这些行的数量，也就是批次中样本的数量。
def cross_entropy(pred, target):
    # [[0.7, 0.2, 0.1],
    #  [0.1, 0.3, 0.6]]
    # 在这个例子中，第一个样本最有可能属于第一个类别（概率为0.7），第二个样本最有可能属于第三个类别（概率为0.6）。
    # 这里，batch_size是2（因为有两行），class_num是3（因为有三列）。
    batch_size, class_num = pred.shape
    pred = softmax(pred)
    target = to_one_hot(target, pred.shape)
    entropy = - np.sum(target * np.log(pred), axis=1)
    return sum(entropy) / batch_size

#pred 和 target 最初是 PyTorch 张量（torch.Tensor），而 cross_entropy 函数是使用 NumPy 库实现的，它期望接收 NumPy 数组作为输入。
# 因此，我们需要将 PyTorch 张量转换为 NumPy 数组，以便能够传递给 cross_entropy 函数。
print(cross_entropy(pred.numpy(), target.numpy()), "手动实现交叉熵")

print(np.log(2.7))