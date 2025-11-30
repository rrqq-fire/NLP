#coding:utf8

import torch
import torch.nn as nn
import jieba
import numpy as np
import random
import json
from torch.utils.data import DataLoader

"""
基于pytorch的网络编写一个分词模型
我们使用jieba分词的结果作为训练数据
看看是否可以得到一个效果接近的神经网络模型
"""

class TorchModel(nn.Module):
    def __init__(self, input_dim, hidden_size, num_rnn_layers, vocab):
        super(TorchModel, self).__init__()
        self.embedding = nn.Embedding(len(vocab) + 1, input_dim, padding_idx=0) #shape=(vocab_size, dim)
        #词汇表的大小加一，因为索引从0开始，所以需要额外的空间来表示词汇表中的所有词汇。
        self.rnn_layer = nn.RNN(input_size=input_dim,
                            hidden_size=hidden_size,
                            batch_first=True,
                            num_layers=num_rnn_layers,
                            )
        self.classify = nn.Linear(hidden_size, 2)  # w = hidden_size * 2，表示词或非词
        #交叉熵：https://blog.csdn.net/anshiquanshu/article/details/114752800
        self.loss_func = nn.CrossEntropyLoss(ignore_index=-100) #针对的输出的label

    #当输入真实标签，返回loss值；无真实标签，返回预测值
    def forward(self, x, y=None):
        x = self.embedding(x)  #input shape: (batch_size, sen_len), output shape:(batch_size, sen_len, input_dim)
        #将输入数据 x 传递给 RNN 层，更新 x 为 RNN 层的输出序列，并忽略最终隐藏状态。
        x, _ = self.rnn_layer(x)  #output shape:(batch_size, sen_len, hidden_size)
        y_pred = self.classify(x)   #output shape:(batch_size, sen_len, 2) -> y_pred.view(-1, 2) (batch_size*sen_len, 2)
        #当 y 不为 None 时，意味着我们处于训练模式，模型需要计算损失值来指导梯度下降和参数更新。
        if y is not None:
            #cross entropy
            #y_pred : n, class_num    [[1,2,3], [3,2,1]]
            #y      : n               [0,       1      ]

            #y:batch_size, sen_len  = 2 * 5
            #[[0,0,1,0,1],[0,1,0, -100, -100]]  y
            #[0,0,1,0,1,  0,1,0,-100.-100]    y.view(-1) shape= n = batch_size*sen_len，连起来了
            return self.loss_func(y_pred.reshape(-1, 2), y.view(-1))
            #y_pred.reshape(-1, 2)将 y_pred 重塑为 (batch_size * sequence_length, 2)。
            #-1：表示自动计算这一维的大小。PyTorch 会根据原始张量的总元素数量和指定的其他维度（在这里是2）来推断这一维的大小。
            # 这是因为交叉熵损失函数期望的输入形状是 (N, C)，其中 N 是样本数量，C 是类别数量。
            #eg:[[[0.7, 0.3], [0.4, 0.6], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]],
            #   [[0.6, 0.4], [0.3, 0.7], [0.9, 0.1], [0.2, 0.8], [0.1, 0.9]]] (2*5*2)
            #-->[[0.7, 0.3], [0.4, 0.6], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8],
            #   [0.6, 0.4], [0.3, 0.7], [0.9, 0.1], [0.2, 0.8], [0.1, 0.9]] (2*5*2/num_classes(2)=10*2)
        #意义在于处理模型的非训练模式，即推理或评估模式。在这些模式下，我们不提供真实标签 y，而是希望模型根据输入数据 x 给出预测结果。
        else:
            return y_pred

class Dataset:
    def __init__(self, corpus_path, vocab, max_length):
        self.vocab = vocab
        self.corpus_path = corpus_path
        self.max_length = max_length
        self.load()

    def load(self):
        self.data = []
        with open(self.corpus_path, encoding="utf8") as f:
            for line in f:
                sequence = sentence_to_sequence(line, self.vocab)#将文本行转换为数字序列。
                label = sequence_to_label(line)#为文本行生成标签，通常是0（非词边界）和1（词边界）。
                sequence, label = self.padding(sequence, label)#将序列和标签截断到 max_length，如果它们太长。如果它们太短，则用0（序列）或-100（标签）填充。
                #假设 max_length 是 10，序列和标签长度都是7，不需要填充。
                # 序列：[1, 2, 3, 4, 5, 6, 7, 0, 0, 0]
                # 标签：[0, 0, 0, 0, 1, 0, 1, -100, -100, -100]
                # 序列张量：torch.LongTensor([1, 2, 3, 4, 5, 6, 7, 0, 0, 0])
                # 标签张量：torch.LongTensor([0, 0, 0, 0, 1, 0, 1, -100, -100, -100])
                sequence = torch.LongTensor(sequence)
                label = torch.LongTensor(label)
                #self.data 现在包含：[[torch.LongTensor([1, 2, 3, 4, 5, 6, 7, 0, 0, 0]), torch.LongTensor([0, 0, 0, 0, 1, 0, 1, -100, -100, -100])]]
                self.data.append([sequence, label])
                #使用部分数据做展示，使用全部数据训练时间会相应变长
                if len(self.data) > 10000:
                    break

    #将文本截断或补齐到固定长度
    def padding(self, sequence, label):
        sequence = sequence[:self.max_length]
        sequence += [0] * (self.max_length - len(sequence))
        label = label[:self.max_length]
        label += [-100] * (self.max_length - len(label))
        return sequence, label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        #返回数据列表中指定索引的项。
        return self.data[item]

#文本转化为数字序列，为embedding做准备
def sentence_to_sequence(sentence, vocab):
    sequence = [vocab.get(char, vocab['unk']) for char in sentence]
    #查找每个字符对应的索引。如果字符不在词汇表中，我们使用 'unk'（未知）作为默认值。
    return sequence

#基于结巴生成分级结果的标注
def sequence_to_label(sentence):
    #lcut 函数的主要功能是将中文字符串进行分词处理，并将分词结果以列表（list）的形式返回。这个函数的名字中的 “l” 代表 “list”，意味着返回的结果是一个列表，其中包含了分词后的每一个词语
    words = jieba.lcut(sentence)
    label = [0] * len(sentence)
    pointer = 0 #初始化一个指针变量，用于跟踪当前处理到句子中的哪个位置。
    for word in words:
        pointer += len(word) #更新指针位置，跳过当前处理的词的长度。
        label[pointer - 1] = 1 #在指针指向的位置（即当前词的最后一个字符）标记为1，表示这是一个词的边界。
    return label

#加载字表
def build_vocab(vocab_path):
    vocab = {}
    #as 是 with 语句和 open 函数中的一个关键字，用于将打开的文件对象赋值给变量 f。
    # f 是一个变量名，它将在 with 语句的代码块中被用作文件对象的引用。
    with open(vocab_path, "r", encoding="utf8") as f:
        #for index, line in enumerate(f):：使用 enumerate 函数遍历文件的每一行，同时获取当前行的索引（index）和内容（line）。
        #enumerate 会返回一个包含索引和对应元素的元组。
        for index, line in enumerate(f):
            char = line.strip()
            vocab[char] = index + 1   #每个字对应一个序号
    vocab['unk'] = len(vocab) + 1 #它的值是当前字典长度加1，确保它有一个唯一的索引。
    return vocab

#建立数据集，该加载器可以用于批量加载和打乱数据集，以便在训练机器学习模型时使用。
def build_dataset(corpus_path, vocab, max_length, batch_size):
    dataset = Dataset(corpus_path, vocab, max_length) #diy __len__ __getitem__
    # DataLoader：PyTorch 中的一个类，用于创建数据迭代器，它可以批量加载数据，并且可以设置是否打乱数据。
    # dataset：DataLoader 的第一个参数，表示要加载的数据集。
    # shuffle=True：DataLoader 的一个参数，设置为 True 表示在每个epoch开始时打乱数据。这有助于模型训练时的泛化能力。
    data_loader = DataLoader(dataset, shuffle=True, batch_size=batch_size) #torch
    return data_loader


def main():
    epoch_num = 5        #训练轮数
    batch_size = 20       #每次训练样本个数
    char_dim = 50         #每个字的维度
    hidden_size = 100     #隐含层维度
    num_rnn_layers = 1    #rnn层数
    max_length = 20       #样本最大长度
    learning_rate = 1e-3  #学习率
    vocab_path = "chars.txt"  #字表文件路径
    corpus_path = "../corpus.txt"  #语料文件路径
    vocab = build_vocab(vocab_path)       #建立字表
    data_loader = build_dataset(corpus_path, vocab, max_length, batch_size)  #建立数据集
    model = TorchModel(char_dim, hidden_size, num_rnn_layers, vocab)   #建立模型
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate)     #建立优化器
    #训练开始
    for epoch in range(epoch_num):
        model.train()
        watch_loss = []
        for x, y in data_loader:
            optim.zero_grad()    #梯度归零
            loss = model.forward(x, y)   #计算loss
            loss.backward()      #计算梯度
            optim.step()         #更新权重
            watch_loss.append(loss.item())  #loss.item() 获取损失值的标量值
        print("=========\n第%d轮平均loss:%f" % (epoch + 1, np.mean(watch_loss))) #%d：这个占位符用于整数。%f：这个占位符用于浮点数。
    #保存模型
    torch.save(model.state_dict(), "model.pth")
    return

#最终预测
def predict(model_path, vocab_path, input_strings):
    #配置保持和训练时一致
    char_dim = 50  # 每个字的维度
    hidden_size = 100  # 隐含层维度
    num_rnn_layers = 1  # rnn层数
    vocab = build_vocab(vocab_path)       #建立字表
    model = TorchModel(char_dim, hidden_size, num_rnn_layers, vocab)   #建立模型
    model.load_state_dict(torch.load(model_path))   #加载训练好的模型权重
    model.eval()
    for input_string in input_strings:
        #逐条预测
        x = sentence_to_sequence(input_string, vocab)
        with torch.no_grad():
            result = model.forward(torch.LongTensor([x]))[0]
            result = torch.argmax(result, dim=-1)
            #预测出的01序列，计算 result 在最后一个维度（即每个时间步的类别概率）上的最大值索引，这代表了模型预测的类别（0或1）。
            #在预测为1的地方切分，将切分后文本打印出来
            for index, p in enumerate(result):
                if p == 1:#如果 p 为 1，表示当前字符是词的边界，因此在打印时会在字符后面添加一个空格。
                    print(input_string[index], end=" ")
                else:#如果 p 不为 1，表示当前字符不是词的边界，因此在打印时不会添加空格，字符会紧跟前一个字符。
                    print(input_string[index], end="")
            print()


#在 if __name__ == "__main__": 这个条件判断下的代码块中的内容，只有在当前脚本被直接运行时才会执行。
# 这意味着，如果你的脚本中有很多代码，但只有部分代码被放在了这个条件判断下，那么只有这部分代码会在直接运行这个脚本时执行。
if __name__ == "__main__":
    # main()
    input_strings = ["同时国内有望出台新汽车刺激方案",
                     "沪胶后市有望延续强势",
                     "经过两个交易日的强势调整后",
                     "昨日上海天然橡胶期货价格再度大幅上扬"]
    
    predict("model.pth", "chars.txt", input_strings)

