#coding: utf-8

#基于训练好的词向量模型进行聚类
#聚类采用Kmeans算法
import math
import re
import json
import jieba
import numpy as np
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from collections import defaultdict

#输入模型文件路径
#加载训练好的模型
def load_word2vec_model(path):
    model = Word2Vec.load(path)
    return model

def load_sentence(path):
    sentences = set()
    with open(path, encoding="utf8") as f:
        for line in f:
            sentence = line.strip()
            #使用jieba.cut函数对当前行的文本进行分词，" ".join(...)将分词结果连接成一个字符串，单词之间以空格分隔，然后将这个字符串添加到sentences集合中。集合会自动去除重复的元素。
            sentences.add(" ".join(jieba.cut(sentence)))
    print("获取句子数量：", len(sentences))
    return sentences

#将文本向量化
def sentences_to_vectors(sentences, model):
    vectors = []
    for sentence in sentences:
        words = sentence.split()  #sentence是分好词的，空格分开。将当前句子按照空格分割成单词列表。由于句子已经是分词后的，所以这里直接分割即可。
        vector = np.zeros(model.vector_size)#两个数字代表了"今天"这个词在二维空间中的坐标，或者说是它的向量表示。
        #所有词的向量相加求平均，作为句子向量
        for word in words:
            try:
                vector += model.wv[word]#尝试从模型中获取当前词的向量，并将其加到vector上。model.wv是一个字典，键是词，值是对应的向量。
            except KeyError:
                #部分词在训练中未出现，用全0向量代替
                vector += np.zeros(model.vector_size)#如果词不在模型的词汇表中，则向vector添加一个全零向量。
        vectors.append(vector / len(words))# 计算当前句子的向量表示，即所有词向量的平均值，并将其添加到vectors列表中。
    return np.array(vectors)# 将vectors列表转换成NumPy数组，并返回


def main():
    model = load_word2vec_model("model.w2v") #加载词向量模型
    sentences = load_sentence("titles.txt")  #加载所有标题
    vectors = sentences_to_vectors(sentences, model)   #将所有标题向量化

    n_clusters = int(math.sqrt(len(sentences)))  #指定聚类数量,使用了所有句子数量的平方根作为聚类的数量
    print("指定聚类数量：", n_clusters)
    kmeans = KMeans(n_clusters)  #定义一个kmeans计算类
    kmeans.fit(vectors)          #进行聚类计算,- 这行代码对向量列表vectors执行K-Means聚类算法，以确定每个向量（即每个句子）所属的聚类。

    sentence_label_dict = defaultdict(list)#用于存储具有相同聚类标签的句子。
    for sentence, label in zip(sentences, kmeans.labels_):  #取出句子和标签
        sentence_label_dict[label].append(sentence)         #同标签的放到一起

    #计算类内距离
    density_dict = defaultdict(list)
    for vector_index, label in enumerate(kmeans.labels_):
        vector = vectors[vector_index]   #某句话的向量
        center = kmeans.cluster_centers_[label]  #对应的类别中心向量,这是一个数组，包含了每个聚类中心的坐标
        distance = cosine_distance(vector, center)  #计算距离.余弦距离=A*B/|A|*|B|
        density_dict[label].append(distance)    #保存下来
    for label, distance_list in density_dict.items():
        density_dict[label] = np.mean(distance_list)   #对于每一类，将类内所有文本到中心的向量余弦值取平均
        #key=lambda x:x[1]告诉 sorted() 函数依据key元素的值来进行排序。
    density_order = sorted(density_dict.items(), key=lambda x:x[1], reverse=True)  #按照平均距离排序，向量夹角余弦值越接近1，距离越小,余弦距离越接近0，表示两个向量越相似；越接近-1或1，表示两个向量越不相似。

    #按照余弦距离顺序输出
    for label, distance_avg in density_order:
        print("cluster %s , avg distance %f: " % (label, distance_avg))
        sentences = sentence_label_dict[label]
        for i in range(min(10, len(sentences))):  #随便打印几个，太多了看不过来
            print(sentences[i].replace(" ", ""))
        print("---------")

#向量余弦距离.在文本处理中，我们通常关心的是文本（或句子）之间的相对方向，而不是它们的大小。例如，两个句子可能包含不同数量的词，但仍然可以表达相似的意思。
def cosine_distance(vec1, vec2):
    vec1 = vec1 / np.sqrt(np.sum(np.square(vec1)))  #A/|A|
    vec2 = vec2 / np.sqrt(np.sum(np.square(vec2)))  #B/|B|
    return np.sum(vec1 * vec2)

#欧式距离
def eculid_distance(vec1, vec2):
    return np.sqrt((np.sum(np.square(vec1 - vec2))))

if __name__ == "__main__":
    main()