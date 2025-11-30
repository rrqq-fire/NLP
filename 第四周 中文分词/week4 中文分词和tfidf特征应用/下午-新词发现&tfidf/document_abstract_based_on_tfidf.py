import jieba
import math
import os
import random
import re
import json
from collections import defaultdict
from calculate_tfidf import calculate_tfidf, tf_idf_topk
"""
基于tfidf实现简单文本摘要
"""

jieba.initialize()

#加载文档数据（可以想象成网页数据），计算每个网页的tfidf字典
def load_data(file_path):
    corpus = []
    with open(file_path, encoding="utf8") as f:
        documents = json.loads(f.read())
        for document in documents:
            # assert 是一个关键字，用于断言某个条件是否为真。如果 assert 语句中的条件为真，则程序继续执行；
            # 如果条件为假（即表达式结果为 False），则程序抛出一个 AssertionError 异常。
            assert "\n" not in document["title"]
            assert "\n" not in document["content"]
            corpus.append(document["title"] + "\n" + document["content"])
        tf_idf_dict = calculate_tfidf(corpus)
    return tf_idf_dict, corpus

#计算每一篇文章的摘要
#输入该文章的tf_idf词典，和文章内容
#top为人为定义的选取的句子数量
#过滤掉一些正文太短的文章，因为正文太短在做摘要意义不大
def generate_document_abstract(document_tf_idf, document, top=3):
    #document = "今天天气很好！我们去郊游吗？大家都非常高兴。"-->['今天天气很好', '我们去郊游吗', '大家都非常高兴']
    #re.split 函数将 document 按照上述模式中的任何一个符号分割，返回一个列表，列表中的每个元素都是 document 中的一个子字符串。
    sentences = re.split("？|！|。", document)
    #过滤掉正文在五句以内的文章
    if len(sentences) <= 5:
        return None
    result = []
    #numerate用于列表（或其他可迭代对象），提供元素的索引和值。numerate 会为列表中的每个元素生成一个包含索引（index）和元素值（sentence）的元组
    #.items() 方法是字典（dict）的方法，用于迭代字典中的键值对!
    for index, sentence in enumerate(sentences):
        sentence_score = 0
        words = jieba.lcut(sentence)
        for word in words:
            #document_tf_idf下面定义了
            sentence_score += document_tf_idf.get(word, 0)
        sentence_score /= (len(words) + 1)
        result.append([sentence_score, index])
    result = sorted(result, key=lambda x:x[0], reverse=True)
    #权重最高的可能依次是第10，第6，第3句，将他们调整为出现顺序比较合理，即3,6,10
    important_sentence_indexs = sorted([x[1] for x in result[:top]])
    #使用句号将最重要的句子连接起来，形成文档的摘要。
    return "。".join([sentences[index] for index in important_sentence_indexs])

#生成所有文章的摘要
def generate_abstract(tf_idf_dict, corpus):
    res = []
    for index, document_tf_idf in tf_idf_dict.items():
        #corpus = [
        #"Document 1\nThis is the content of document 1. It includes several sentences.",
        #"Document 2\nThis is the content of document 2. It is different from the first one."]
        #-->
        #title = "Document 1"
        #content = "This is the content of document 1. It includes several sentences."
        title, content = corpus[index].split("\n")
        abstract = generate_document_abstract(document_tf_idf, content)
        if abstract is None:
            continue
        corpus[index] += "\n" + abstract
        res.append({"标题":title, "正文":content, "摘要":abstract})
    return res


if __name__ == "__main__":
    path = "news.json"
    tf_idf_dict, corpus = load_data(path)
    res = generate_abstract(tf_idf_dict, corpus)
    #writer：这是文件对象的变量名，用于后续的文件操作。
    #abstract.json 文件是在执行您提供的代码时创建的。这个文件之前并不需要存在
    writer = open("abstract.json", "w", encoding="utf8")
    #这个函数调用将Python对象 res 转换为JSON格式的字符串。
    #indent=2：这个参数指定了JSON字符串的缩进级别，使得输出的JSON文件格式化，更易于阅读。
    writer.write(json.dumps(res, ensure_ascii=False, indent=2))
    writer.close()
