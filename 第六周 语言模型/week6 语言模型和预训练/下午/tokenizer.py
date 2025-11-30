import torch
import math
import numpy as np
from transformers import BertModel
from transformers import BertTokenizer
'''

关于transformers自带的序列化工具
模型文件下载 https://huggingface.co/models

'''

# bert = BertModel.from_pretrained(r"F:\Desktop\work_space\pretrain_models\bert-base-chinese", return_dict=False)
# 用于加载预训练的BERT分词器。这里加载的是中文版的BERT分词器。
tokenizer = BertTokenizer.from_pretrained(r"C:\Users\86188\OneDrive - 厦门大学(马来西亚分校)\桌面\【八斗学院】\八斗精品课\第六周 语言模型\bert-base-chinese")

string = "咱呀么老百姓今儿个真高兴"
#分字
tokens = tokenizer.tokenize(string)
print("分字：", tokens)
#编码，前后自动添加了[cls]和[sep]
encoding = tokenizer.encode(string)
print("编码：", encoding)
#文本对编码, 形式[cls] string1 [sep] string2 [sep]
string1 = "今天天气真不错"
string2 = "明天天气怎么样"
encoding = tokenizer.encode(string1, string2)#对两个字符串进行编码，并返回一个包含多个编码信息的字典。
print("文本对编码：", encoding)
#同时输出attention_mask和token_type编码
#attention_mask：注意力掩码，用于指示哪些位置是有效的分词（1表示有效，0表示无效）。
#token_type_ids：标记类型ID，用于区分两个文本的分词（第一个文本的分词为0，第二个文本的分词为1）。
encoding = tokenizer.encode_plus(string1, string2)
print("全部编码：", encoding)


