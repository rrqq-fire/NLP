import jieba
import math
import os
import json
from collections import defaultdict

"""
tfidf的计算和使用
"""

#统计tf和idf值，TF Dict 显示了每个文档中每个词的出现频率，而 IDF Dict 显示了每个词出现在多少个文档中。
def build_tf_idf_dict(corpus):
    tf_dict = defaultdict(dict)  #key:文档序号，value：dict，文档中每个词出现的频率
    idf_dict = defaultdict(set)  #key:词， value：set，文档序号，最终用于计算每个词在多少篇文档中出现过
    #遍历语料库中的每个文档，text_index 是文档索引，text_words 是文档中的词列表。
    for text_index, text_words in enumerate(corpus):
        #对于每个词，更新其在当前文档的频率，并记录它出现的文档索引。
        for word in text_words:
            if word not in tf_dict[text_index]:
                tf_dict[text_index][word] = 0
            tf_dict[text_index][word] += 1
            # 将当前处理的文档索引 text_index 添加到 idf_dict 字典中对应单词 word 的文档索引集合中。
            # 这个集合记录了包含特定单词 word 的所有文档的索引。
            #存储文档数量（一个整数）比存储文档索引集合（一个集合）更节省空间
            idf_dict[word].add(text_index)
    #将之前创建的 idf_dict 字典中的值（即每个单词出现的文档索引集合）转换成每个单词出现的文档数量。
    idf_dict = dict([(key, len(value)) for key, value in idf_dict.items()])
    return tf_dict, idf_dict

#根据tf值和idf值计算tfidf
def calculate_tf_idf(tf_dict, idf_dict):
    tf_idf_dict = defaultdict(dict)
    for text_index, word_tf_count_dict in tf_dict.items():
        #word_tf_count_dict记录了每个文档中每个词的词频（TF）。
        for word, tf_count in word_tf_count_dict.items():
            tf = tf_count / sum(word_tf_count_dict.values())
            #=左边表示：在 tf_idf_dict 中为特定文档和单词分配一个值
            #tf-idf = tf * log(文档的总数D/(idf + 1))，+ 1 是为了避免除以零的情况
            tf_idf_dict[text_index][word] = tf * math.log(len(tf_dict)/(idf_dict[word]+1))
    return tf_idf_dict

#输入语料 list of string
#["xxxxxxxxx", "xxxxxxxxxxxxxxxx", "xxxxxxxx"]
def calculate_tfidf(corpus):
    #先进行分词
    corpus = [jieba.lcut(text) for text in corpus]
    tf_dict, idf_dict = build_tf_idf_dict(corpus)
    tf_idf_dict = calculate_tf_idf(tf_dict, idf_dict)
    return tf_idf_dict

#根据tfidf字典，显示每个领域topK的关键词
#print_word：这是一个布尔值，默认为True，表示是否打印每个文档的关键词。
#paths：这是一个可选参数，默认为空列表，通常用于存储与每个文档对应的文件路径或标识信息。
def tf_idf_topk(tfidf_dict, paths=[], top=10, print_word=True):
    topk_dict = {}
    for text_index, text_tfidf_dict in tfidf_dict.items():
        #text_tfidf_dict.items()：这个方法调用返回 text_tfidf_dict 字典中的所有键值对（即每个单词及其对应的 TF-IDF 值）。
        #lambda x:x[1] 是一个匿名函数，它告诉 sorted 函数根据列表中每个元素（即每个键值对）的第二个元素（x[1]）进行排序。
        word_list = sorted(text_tfidf_dict.items(), key=lambda x:x[1], reverse=True)
        topk_dict[text_index] = word_list[:top]
        if print_word:
            #打印当前文档的索引和路径。例如，对于第一个文档（text_index 为0），将打印 0 /path/to/doc1。
            print(text_index, paths[text_index])
            for i in range(top):
                print(word_list[i])
            print("----------")
    return topk_dict

def main():
    #要读取的文本文件所在的目
    dir_path = r"category_corpus/"
    corpus = []
    paths = []
    #使用 os.listdir(dir_path) 列出 dir_path 目录中的所有文件和子目录
    for path in os.listdir(dir_path):
        #将目录路径和文件名组合成完整的文件路径。
        path = os.path.join(dir_path, path)
        #检查当前文件的路径是否以 .txt 结尾，确保只处理文本文件。
        if path.endswith("txt"):
            #打开当前文本文件，使用 UTF-8 编码读取文件内容，并将其添加到 corpus 列表中。
            corpus.append(open(path, encoding="utf8").read())
            #获取当前文件的基本名称（即去掉路径部分的文件名），并将其添加到 paths 列表中。
            paths.append(os.path.basename(path))
    tf_idf_dict = calculate_tfidf(corpus)
    tf_idf_topk(tf_idf_dict, paths)

if __name__ == "__main__":
    main()