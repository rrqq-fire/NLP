import math
from collections import defaultdict

class NewWordDetect:
    def __init__(self, corpus_path):
        self.max_word_length = 5
        self.word_count = defaultdict(int)
        self.left_neighbor = defaultdict(dict)
        self.right_neighbor = defaultdict(dict)
        self.load_corpus(corpus_path)
        self.calc_pmi()
        self.calc_entropy()
        self.calc_word_values()


    #加载语料数据，并进行统计
    def load_corpus(self, path):
        with open(path, encoding="utf8") as f:
            # 逐行读取文件，去除每行的首尾空白字符。
            for line in f:
                sentence = line.strip()
                # 对每个句子，使用不同的词长（从1到最大词长）进行统计。
                for word_length in range(1, self.max_word_length):
                    self.ngram_count(sentence, word_length)
        return

    #按照窗口长度取词,并记录左邻右邻
    def ngram_count(self, sentence, word_length):
        for i in range(len(sentence) - word_length + 1):
            word = sentence[i:i + word_length]
            #更新词频统计。
            self.word_count[word] += 1
            #如果词的左边有字符，记录左邻字符。
            if i - 1 >= 0:
                char = sentence[i - 1]
                #从 self.left_neighbor[word]（即当前词的左邻字符字典）中获取 char 这个键的值。
                #如果 char 这个键存在，就返回它的值；如果不存在，就返回默认值 0。
                #将获取到的值（如果键存在，就是 char 出现的次数；如果键不存在，就是 0）加 1，表示 char 作为 word 的左邻字符又出现了一次。
                self.left_neighbor[word][char] = self.left_neighbor[word].get(char, 0) + 1
            if i + word_length < len(sentence):
                char = sentence[i +word_length]
                self.right_neighbor[word][char] = self.right_neighbor[word].get(char, 0) + 1
        return

    #计算熵
    def calc_entropy_by_word_count_dict(self, word_count_dict):
        #计算word_count_dict字典中所有值的总和，即文本中单词的总数。
        # my_dict = {'a': 1, 'b': 2, 'c': 3}
        # values = my_dict.values()
        # print(values)  # 输出: dict_values([1, 2, 3])
        total = sum(word_count_dict.values())
        entropy = sum([-(c / total) * math.log((c / total), 10) for c in word_count_dict.values()])
        return entropy

    #计算左右熵
    def calc_entropy(self):
        self.word_left_entropy = {}
        self.word_right_entropy = {}
        for word, count_dict in self.left_neighbor.items():
            self.word_left_entropy[word] = self.calc_entropy_by_word_count_dict(count_dict)
        for word, count_dict in self.right_neighbor.items():
            self.word_right_entropy[word] = self.calc_entropy_by_word_count_dict(count_dict)


    #统计每种词长下的词总数
    def calc_total_count_by_length(self):
        #它允许字典在访问不存在的键时提供一个默认值，这里是 int 类型的默认值 0。
        self.word_count_by_length = defaultdict(int)
        #遍历 self.word_count 字典中的所有项。self.word_count 是一个字典，存储了每个词及其出现的次数。
        # items() 方法返回一个包含字典所有键值对的视图，这里的键是词（字符串），值是该词出现的次数（整数）。
        for word, count in self.word_count.items():
            #对于每个单词，根据其长度（len(word)）作为键，在 self.word_count_by_length 字典中增加该长度的计数。
            # 具体来说，就是将该长度对应的值增加 count（即该单词出现的次数）。
            self.word_count_by_length[len(word)] += count
        return

    #计算互信息(pointwise mutual information)
    def calc_pmi(self):
        self.calc_total_count_by_length()
        self.pmi = {}
        for word, count in self.word_count.items():
            p_word = count / self.word_count_by_length[len(word)]
            p_chars = 1
            for char in word:
                #该单词出现次数除以相同长度单词的总数。
                p_chars *= self.word_count[char] / self.word_count_by_length[1]
            #计算字符出现的概率，即字符出现次数除以长度为1的单词总数。
            self.pmi[word] = math.log(p_word / p_chars, 10) / len(word)
        return

    def calc_word_values(self):
        self.word_values = {}
        for word in self.pmi:
            #检查当前单词 word 的长度是否小于2，或者是否包含中文逗号“，”。如果是，就跳过当前单词，不进行后续计算。
            if len(word) < 2 or "，" in word:
                continue
            #从 self.pmi 字典中获取当前单词 word 的PMI值。如果 word 不在 self.pmi 中，就使用默认值 1e-3（一个很小的数，接近于0）。
            pmi = self.pmi.get(word, 1e-3)
            le = self.word_left_entropy.get(word, 1e-3)
            re = self.word_right_entropy.get(word, 1e-3)
            #词值是将PMI值与左右熵中的较小值相乘得到的一个值。这个值的目的是综合考虑单词的互信息和上下文多样性。
            # 一个单词的PMI值高，表示它与其上下文相关性强；而左右熵中的较小值高，表示单词在不同的上下文中出现的概率比较均匀。
            self.word_values[word] = pmi * min(le, re)

if __name__ == "__main__":
    nwd = NewWordDetect("sample_corpus.txt")
    # print(nwd.word_count)
    # print(nwd.left_neighbor)
    # print(nwd.right_neighbor)
    # print(nwd.pmi)
    # print(nwd.word_left_entropy)
    # print(nwd.word_right_entropy)

    #对 nwd.word_values 字典中的项进行排序，生成一个列表 value_sort。
    # key=lambda x:x[1]：指定排序的依据是每个元组的第二个元素（即 count）。
    # reverse=True：降序排序，即按照 count 值从大到小排序。
    value_sort = sorted([(word, count) for word, count in nwd.word_values.items()], key=lambda x:x[1], reverse=True)
    #从 value_sort 列表中筛选出单词长度为2的单词，并打印前10个。
    print([x for x, c in value_sort if len(x) == 2][:10])
    print([x for x, c in value_sort if len(x) == 3][:10])
    print([x for x, c in value_sort if len(x) == 4][:10])

