#分词方法：最大正向切分的第一种实现方式

import re
import time

#加载词典
def load_word_dict(path):
    max_word_length = 0
    word_dict = {}  #用set也是可以的。用list会很慢，字典的查找、插入和删除操作的平均时间复杂度是O(1)，这意味着这些操作的速度通常非常快，不受字典大小的影响。
    with open(path, encoding="utf8") as f:
        for line in f:
            word = line.split()[0] #后面的部分（如果有的话）被视为与该词相关的附加信息，例如词频、词性标注或其他元数据。
            word_dict[word] = 0
            max_word_length = max(max_word_length, len(word))
    return word_dict, max_word_length

#先确定最大词长度
#从长向短查找是否有匹配的词
#找到后移动窗口
def cut_method1(string, word_dict, max_len):
    words = [] #初始化一个空列表words用来存储分词结果。列表在查找元素是否存在时，需要遍历整个列表，这在列表很长时可能会比较慢。
    while string != '':
        lens = min(max_len, len(string)) #当剩余字符串长度小于最大词长时，可以直接处理整个剩余字符串，避免了因为最大词长限制而漏掉词的情况。
        word = string[:lens]
        while word not in word_dict:
            if len(word) == 1:
                break
            word = word[:len(word) - 1]
        words.append(word)
        string = string[len(word):]
    return words

#cut_method是切割函数
#output_path是输出路径
def main(cut_method, input_path, output_path): #input是需要进行分词处理的文本数据。
    word_dict, max_word_length = load_word_dict("dict.txt")
    writer = open(output_path, "w", encoding="utf8")
    start_time = time.time()
    with open(input_path, encoding="utf8") as f:
        for line in f:
            words = cut_method(line.strip(), word_dict, max_word_length)
            writer.write(" / ".join(words) + "\n") #将分词结果用“/”连接，并写入输出文件。
    writer.close()
    print("耗时：", time.time() - start_time)
    return


string = "测试字符串"
word_dict, max_len = load_word_dict("dict.txt")
print(cut_method1(string, word_dict, max_len))

main(cut_method1, "corpus.txt", "cut_method1_output.txt")
