#coding:utf8
import torch
import torch.nn as nn

'''
embedding层的处理
'''
#embedding层有一组w要更新，后续训练时还有一组或几组w要更新;
# embedding_layer.weight是嵌入层中存储词汇嵌入向量的权重矩阵，
# 而embedding_out是这些嵌入向量在给定输入数据下的输出结果。权重矩阵在训练过程中会被优化，而输出则是这些优化后的嵌入向量的实际应用。
num_embeddings = 8  #通常对于nlp任务，此参数为字符集字符总数，需要多少个随机的向量。eg:英文字母，26个
embedding_dim = 5   #每个字符向量化后的向量维度
embedding_layer = nn.Embedding(num_embeddings, embedding_dim, padding_idx=0)
print("随机初始化权重") #每次输出的结果都不一样
print(embedding_layer.weight)
print("################")

#构造字符表
vocab = {
    "[pad]" : 0,
    "a" : 1,
    "b" : 2,
    "c" : 3,
    "d" : 4,
    "e" : 5,
    "f" : 6,
    "[unk]" : 7   #样本中有位置字符
}

#你好中国->你好 中国 ->[3,2]
def str_to_sequence(string, vocab):
    seq = [vocab.get(s, vocab["[unk]"]) for s in string][:5]

    if len(seq) < 5:
         seq += [vocab["[pad]"]] * (5 - len(seq))
         return seq
    return [vocab[s] for s in string]

string1 = "abcde"
string2 = "ddccb"
string3 = "fedab"

sequence1 = str_to_sequence(string1, vocab)
sequence2 = str_to_sequence(string2, vocab)
sequence3 = str_to_sequence(string3, vocab)

print(sequence1)
print(sequence2)
print(sequence3)

x = torch.LongTensor([sequence1, sequence2, sequence3])
embedding_out = embedding_layer(x) #是的，embedding_out 是通过使用 embedding_layer.weight 来计算得到的。
# 第一个样本 [1, 2, 3, 4, 0] 中的每个数字都对应 embedding_layer.weight 中的一行。
# 因此，第一个样本的嵌入向量是 [embedding_layer.weight[1], embedding_layer.weight[2], embedding_layer.weight[3], embedding_layer.weight[4], embedding_layer.weight[0]]。
# 这个过程对每个样本重复进行，最终生成一个形状为 (batch_size, sequence_length, embedding_dim) 的张量。
print(embedding_out)


# 为了让不同长度的训练样本能够放在同一个batch中，需要将所有样本补齐或截断到相同长度
# padding 补齐
# [1,2,3,0,0]
# [1,2,3,4,0]
# [1,2,3,4,5]
# 截断
# [1,2,3,4,5,6,7] -> [1,2,3,4,5]      少做截断，多做补0
