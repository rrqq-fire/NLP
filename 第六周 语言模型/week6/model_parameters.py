import torch
import math
import torch.nn as nn
import numpy as np
from transformers import BertModel

model = BertModel.from_pretrained(r"C:\Users\86188\OneDrive - 厦门大学(马来西亚分校)\桌面\【八斗学院】\八斗精品课\第六周 语言模型\bert-base-chinese", return_dict=False)
n = 2                       # 输入最大句子个数
vocab = 21128               # 词表数目
max_sequence_length = 512   # 最大句子长度
embedding_size = 768        # embedding维度
hide_size = 3072            # 隐藏层维数
num_layers = 12              # 隐藏层层数

# embedding过程中的参数，其中 vocab * embedding_size是词表embedding参数， max_sequence_length * embedding_size是位置参数， n * embedding_size是句子参数
# embedding_size + embedding_sizes是layer_norm层参数
#得到的是模型中所有嵌入层的参数总数
# Layer Normalization层通常有两个参数：缩放参数（gamma）和偏移参数（beta）：缩放参数（Gamma）作用：用于对归一化后的数据进行缩放。它允许模型在归一化的基础上调整输出的幅度。
#偏移参数（Beta）作用：用于对归一化后的数据进行平移。它允许模型在归一化的基础上调整输出的偏移量。
embedding_parameters = vocab * embedding_size + max_sequence_length * embedding_size + n * embedding_size + embedding_size + embedding_size

# self_attention过程的参数, 其中embedding_size * embedding_size是权重参数，embedding_size是bias， *3是K Q V三个
self_attention_parameters = (embedding_size * embedding_size + embedding_size) * 3

# self_attention_out参数自注意力的输出经过一个线性变换，包括一个权重矩阵和一个偏置向量。 其中 embedding_size * embedding_size + embedding_size + embedding_size是self输出的线性层参数，embedding_size + embedding_size是layer_norm层参数
self_attention_out_parameters = embedding_size * embedding_size + embedding_size + embedding_size + embedding_size

# 前馈网络包括两个线性层，分别用于将输入转换到隐藏层维度和输出维度。Feed Forward参数 其中embedding_size * hide_size + hide_size第一个线性层，embedding_size * hide_size + embedding_size第二个线性层，
# embedding_size + embedding_size是layer_norm层
# embedding_size * hidden_size。这个矩阵将输入的特征向量从 embedding_size 维度映射到 hidden_size 维度。
#大小为 hidden_size * embedding_size。这个矩阵将特征从 hidden_size 维度映射回 embedding_size 维度。
#偏置向量的大小通常与输出的维度相同。因为每个输出单元（或神经元）都需要一个偏置项来调整其输出.
feed_forward_parameters = embedding_size * hide_size + hide_size + embedding_size * hide_size + embedding_size + embedding_size + embedding_size

# pool_fc层参数。将序列的特征转换为一个固定大小的向量，通常用于分类任务.
pool_fc_parameters = embedding_size * embedding_size + embedding_size

# 模型总参数 = embedding层参数 + self_attention参数 + self_attention_out参数 + Feed_Forward参数 + pool_fc层参数
all_paramerters = embedding_parameters + (self_attention_parameters + self_attention_out_parameters + \
    feed_forward_parameters) * num_layers + pool_fc_parameters
print("模型实际参数个数为%d" % sum(p.numel() for p in model.parameters()))
print("diy计算参数个数为%d" % all_paramerters)
