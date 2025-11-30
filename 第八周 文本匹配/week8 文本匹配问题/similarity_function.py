import json
import numpy as np
import jieba

'''

包含编辑距离和jaccard距离的实现

'''

#编辑距离
def editing_distance(string1, string2):
    #多1，以处理空字符串的情况。
    matrix = np.zeros((len(string1) + 1, len(string2) + 1))
    #将 string1 的前 i 个字符转换为 string2 的空字符串所需的操作数
    for i in range(len(string1) + 1):
        matrix[i][0] = i
    #将 string1 的空字符串转换为 string2 的前 j 个字符所需的操作数
    for j in range(len(string2) + 1):
        matrix[0][j] = j
    for i in range(1, len(string1) + 1):
        for j in range(1, len(string2) + 1):
            if string1[i - 1] == string2[j - 1]:
                d = 0
            else:
                d = 1
            #！!!!矩阵的每个元素 matrix[i][j] 表示 string1 的前 i 个字符和 string2 的前 j 个字符之间的最小编辑距离
            #删除/插入/替换
            matrix[i][j] = min(matrix[i - 1][j] + 1, matrix[i][j - 1] + 1, matrix[i - 1][j - 1] + d)
            print (matrix)
    #最后这个最小值是前面每一步的所有最小值的综合，累计加起来的
    edit_distance = matrix[len(string1)][len(string2)]
    return 1 - edit_distance / max(len(string1), len(string2))


#jaccard距离
def jaccard_distance(string1, string2):
    words1 = set(string1)
    words2 = set(string2)
    distance = len(words1 & words2) / len(words1 | words2)
    return distance


if __name__ == "__main__":
    a = "abcd"
    b = "acde"
    print(editing_distance(a, b))
    print(jaccard_distance(a, b))