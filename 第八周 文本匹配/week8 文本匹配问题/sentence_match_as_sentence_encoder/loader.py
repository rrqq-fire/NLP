# -*- coding: utf-8 -*-

import json
import re
import os
import torch
import random
import jieba
import numpy as np
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
"""
数据加载
"""


class DataGenerator:
    def __init__(self, data_path, config):
        self.config = config
        self.path = data_path
        self.vocab = load_vocab(config["vocab_path"])
        self.config["vocab_size"] = len(self.vocab)
        self.schema = load_schema(config["schema_path"])
        self.train_data_size = config["epoch_data_size"] #由于采取随机采样，所以需要设定一个采样数量，否则可以一直采
        self.data_type = None  #用来标识加载的是训练集还是测试集 "train" or "test"
        self.load()

    def load(self):
        self.data = []#用于存储测试集数据的列表。
        self.knwb = defaultdict(list)#用于存储训练集数据，其中键是标签，值是该标签下所有问题的输入ID列表
        with open(self.path, encoding="utf8") as f:
            for line in f:
                line = json.loads(line)#将每行的JSON字符串解析为Python字典或列表。
                #加载训练集
                if isinstance(line, dict):#检查数据是否为字典，如果是，则认为是训练集数据。
                    self.data_type = "train"#设置数据类型为训练集。
                    #这两行类比下面的question, label = line，一个是对字典的处理，下面是对列表的处理
                    questions = line["questions"]
                    label = line["target"]
                    for question in questions:
                        input_id = self.encode_sentence(question)
                        input_id = torch.LongTensor(input_id)#将问题转换为输入ID
                        self.knwb[self.schema[label]].append(input_id)
                #加载测试集
                else:
                    self.data_type = "test"
                    assert isinstance(line, list)
                    question, label = line
                    input_id = self.encode_sentence(question)
                    input_id = torch.LongTensor(input_id)
                    label_index = torch.LongTensor([self.schema[label]])#将标签 label 转换为对应的索引数字，并创建一个长整型张量。
                    self.data.append([input_id, label_index])#将处理好的输入数据和标签索引作为一个元组追加到 self.data 列表中
        return

    def encode_sentence(self, text):
        input_id = []
        if self.config["vocab_path"] == "words.txt":#检查词汇表路径是否指向一个基于词的词汇表。这个有文件，提前准备好的
            for word in jieba.cut(text):
                input_id.append(self.vocab.get(word, self.vocab["[UNK]"]))
        else:
            for char in text:
                input_id.append(self.vocab.get(char, self.vocab["[UNK]"]))
        input_id = self.padding(input_id)
        return input_id

    #补齐或截断输入的序列，使其可以在一个batch内运算
    def padding(self, input_id):
        input_id = input_id[:self.config["max_length"]]#如果序列长度超过最大长度，截断序列到最大长度。
        input_id += [0] * (self.config["max_length"] - len(input_id))#如果序列长度小于最大长度，用0填充序列直到达到最大长度。
        return input_id

    def __len__(self):#获取数据集的长度
        if self.data_type == "train":
            return self.config["epoch_data_size"]
        else:
            assert self.data_type == "test", self.data_type
            return len(self.data)

    def __getitem__(self, index):#按索引获取数据集中的一个样本
        if self.data_type == "train":
            return self.random_train_sample() #随机生成一个训练样本
        else:
            return self.data[index]

    #依照一定概率生成负样本或正样本
    #负样本从随机两个不同的标准问题中各随机选取一个
    #正样本从随机一个标准问题中随机选取两个
    def random_train_sample(self):
        standard_question_index = list(self.knwb.keys())
        #随机正样本
        if random.random() <= self.config["positive_sample_rate"]:#生成一个 [0, 1) 之间的随机数，如果这个数小于或等于配置中的 positive_sample_rate，则生成正样本
            p = random.choice(standard_question_index)#从标签列表中随机选择一个标签
            #如果选取到的标准问下不足两个问题，则无法选取，所以重新随机一次
            if len(self.knwb[p]) < 2:
                return self.random_train_sample()
            else:
                #从选中标签的问题列表中随机选择两个不同的问题，生成正样本对，并返回它们以及标签 `1`（表示正样本）
                s1, s2 = random.sample(self.knwb[p], 2)
                return [s1, s2, torch.LongTensor([1])]
        #随机负样本
        else:
            #如果不生成正样本，则从标签列表中随机选择两个不同的标签p,n
            p, n = random.sample(standard_question_index, 2)
            #从第一个标签的问题列表中随机选择一个问题，从第二个标签的问题列表中随机选择一个问题，生成负样本对，并返回它们以及标签 `-1`（表示负样本）
            s1 = random.choice(self.knwb[p])
            s2 = random.choice(self.knwb[n])
            return [s1, s2, torch.LongTensor([-1])]



#加载字表或词表
def load_vocab(vocab_path):
    token_dict = {}
    with open(vocab_path, encoding="utf8") as f:
        for index, line in enumerate(f):
            token = line.strip()
            token_dict[token] = index + 1  #0留给padding位置，所以从1开始
    return token_dict

#加载schema
def load_schema(schema_path):
    with open(schema_path, encoding="utf8") as f:
        return json.loads(f.read())

#用torch自带的DataLoader类封装数据
def load_data(data_path, config, shuffle=True):
    #DataGenerator 类负责加载和预处理数据，使其适合模型训练。
    #DataLoader 接受一个数据集（在这里是 dg），并根据提供的参数来加载数据。
    dg = DataGenerator(data_path, config)
    #shuffle=shuffle：根据传入的布尔值决定是否在每个epoch开始时打乱数据。
    dl = DataLoader(dg, batch_size=config["batch_size"], shuffle=shuffle)
    return dl



if __name__ == "__main__":
    from config import Config
    dg = DataGenerator("valid_tag_news.json", Config)
    print(dg[1])
