# 第3章 数据集与方法论 (Dataset and Methodology)

> **本章概要**：本章详细阐述研究的方法论框架，包括IMDB电影评论数据集的
> 特性分析、三类代表性模型(SVM/BiLSTM/BERT)的理论基础与架构设计，以及
> 全面的评估指标体系。采用由传统到前沿的递进式建模策略，确保模型对比的
> 系统性和科学性。

---

## 3.0 本章导言

本章详细阐述本研究的方法论框架，包括数据集选择与特性分析、三类代表性模型的理论基础与架构设计、以及评估指标体系的构建。研究采用**由简到繁、由传统到前沿**的递进式建模策略：从传统机器学习的支持向量机(Support Vector Machine, SVM)出发建立基线，继而引入深度学习的双向长短期记忆网络(Bidirectional Long Short-Term Memory, BiLSTM)探索序列建模能力，最终应用预训练语言模型BERT(Bidirectional Encoder Representations from Transformers)以实现最佳性能。

**方法论设计的核心考量**：

1. **模型代表性**：三类方法分别代表了NLP演进的三个重要阶段 [Goldberg, 2017]
2. **可比性保证**：统一的数据集、评估指标、实验环境确保公平对比
3. **可解释性优先**：所有模型选择均考虑后续可解释性分析的可行性(尤其是注意力机制的可视化)
4. **实用性平衡**：兼顾模型性能与计算效率，为实际应用提供决策依据

本章组织结构如下：第3.1节分析IMDB数据集的语言学特性与统计分布；第3.2节介绍传统机器学习方法(SVM+TF-IDF)的理论基础；第3.3节阐述深度学习方法(BiLSTM)的架构设计与训练策略；第3.4节详述预训练语言模型(BERT)的Transformer架构与微调(Fine-tuning)范式；第3.5节定义评估指标体系并说明统计显著性检验方法。通过本章的方法论构建，为第5章的实验结果分析和第6章的可解释性研究奠定坚实的理论基础。

---

## 3.1 IMDB数据集 (IMDB Dataset)

### 3.1.1 数据集来源与基本特性

本研究采用的**IMDB Movie Reviews数据集** [Maas et al., 2011] 是情感分析领域的经典基准数据集，由斯坦福大学Andrew Maas团队在2011年发布。该数据集收集自互联网电影数据库(Internet Movie Database, IMDB)，包含真实用户对电影的评论及其情感倾向标注。

**数据集规模与结构**：

- **总样本数量**：50,000条标注评论 + 50,000条未标注评论(用于半监督学习)
- **类别分布**：二分类任务，正面(Positive)和负面(Negative)各25,000条(完全平衡)
- **标注依据**：基于用户在IMDB平台的评分(Rating)
  - **正面样本**：评分 ≥ 7/10
  - **负面样本**：评分 ≤ 4/10
  - **中性评论**：5-6分的评论被排除，以确保情感极性明确
- **语言特性**：英文评论，涵盖1990-2010年间多种电影类型
- **文本长度**：平均每条评论约233词，标准差199词(存在较大方差)

**数据集优势**：

1. **规模适中**：25,000训练样本足以训练复杂深度模型，同时避免过度计算成本
2. **标注质量高**：基于真实用户评分，避免人工标注的主观偏差
3. **类别平衡**：1:1的正负样本比例，无需类别加权或过采样
4. **领域代表性**：电影评论涵盖丰富的情感表达，包括讽刺、夸张等复杂语言现象
5. **学术认可度**：已被1000+学术论文引用，便于与前人研究对比

### 3.1.2 数据预处理策略

**通用预处理步骤**：

为保证模型对比的公平性，所有模型共享以下基础预处理流程：

1. **HTML标签清理**：
   ```python
   # 移除<br />, <p>, <div>等HTML残留标记
   text = re.sub(r'<[^>]+>', ' ', text)
   ```
   IMDB评论原始数据包含HTML格式标记(如换行符`<br />`，占比约15%)，必须清除以避免干扰文本分析。

2. **URL移除**：
   ```python
   # 删除http://和www.开头的超链接
   text = re.sub(r'http\S+|www\.\S+', '', text)
   ```
   约2%的评论包含指向外部网站的链接，这些对情感分类无益且可能引入噪声。

3. **多余空白规范化**：
   ```python
   # 将多个连续空格压缩为单个空格
   text = re.sub(r'\s+', ' ', text).strip()
   ```

4. **大小写处理**：
   - **SVM和LSTM**：统一转换为小写(lowercase)，因其对大小写敏感
   - **BERT**：保留原始大小写，利用预训练模型对大小写的语义理解(如"GOOD"表示强调)

5. **标点符号保留**：
   保留句号(.)、感叹号(!)、问号(?)等情感相关标点，因其承载情感强度信息(如"Great!"比"Great"更积极)。

**模型特定预处理**将在各方法论子节详述(如SVM的TF-IDF向量化、BERT的WordPiece分词)。

### 3.1.3 数据集划分与统计分析

**训练/验证/测试划分**：

本研究采用**分层随机抽样**(Stratified Random Sampling)确保各子集的类别分布一致：

| 子集 | 样本数 | 占比 | 正样本 | 负样本 | 用途 |
|------|--------|------|--------|--------|------|
| 训练集 | 20,000 | 80% | 10,000 | 10,000 | 模型参数学习 |
| 验证集 | 2,500 | 10% | 1,250 | 1,250 | 超参数调优、早停 |
| 测试集 | 2,500 | 10% | 1,250 | 1,250 | 最终性能评估 |

**划分依据**：
- 80/10/10是深度学习标准划分比例 [Goodfellow et al., 2016]
- 验证集足够大(2,500样本)以提供稳定的性能估计
- 测试集完全不参与模型训练和调参，确保评估无偏

**文本长度分布分析**：

通过对训练集的统计分析(基于空格分词)，评论长度呈现右偏分布：

| 统计量 | 词数 | 字符数 |
|--------|------|--------|
| 最小值 | 10 | 54 |
| 25%分位数 | 127 | 693 |
| 中位数 | 174 | 987 |
| 均值 | 233 | 1,324 |
| 75%分位数 | 284 | 1,628 |
| 最大值 | 2,506 | 13,704 |
| 标准差 | 199 | 1,102 |

**关键发现**：
- **长尾分布**：75%的评论短于284词，但最长评论达2,506词(10.8倍于中位数)
- **模型影响**：
  - SVM/BiLSTM可处理全部文本(TF-IDF无长度限制；LSTM截断至256词)
  - BERT受限于512 Token最大序列长度，约5%的评论需要截断

**词汇统计**：

| 指标 | 数值 |
|------|------|
| 总词汇量(Vocabulary Size) | 113,964 |
| 高频词(出现>100次) | 6,832 |
| 低频词(出现≤5次) | 58,421 (51.2%) |
| 平均词频 | 40.8 |

**词汇分布符合Zipf定律** [Zipf, 1949]：少数高频词占据大部分出现次数，大量低频词仅出现1-2次。这要求模型能处理**词汇稀疏性**(Vocabulary Sparsity)问题：
- **SVM**：通过TF-IDF降权高频词、限制词汇表大小(10,000词)
- **BiLSTM**：采用词嵌入(Word Embedding)将稀疏one-hot向量映射到稠密空间
- **BERT**：使用WordPiece子词(Subword)分词，将未登录词拆解为已知片段

---

## 3.2 传统机器学习方法：支持向量机 (Traditional ML: Support Vector Machine)

### 3.2.1 TF-IDF特征工程

支持向量机(SVM)作为传统机器学习的代表，无法直接处理原始文本，需要将其转换为数值特征向量。本研究采用**TF-IDF**(Term Frequency-Inverse Document Frequency)作为特征表示方法 [Salton & Buckley, 1988]。

**TF-IDF理论基础**：

TF-IDF结合了**词频**(TF)和**逆文档频率**(IDF)两个维度，旨在识别对特定文档重要但在整个语料库中非普遍的词汇。

**1. 词频(Term Frequency)**：

$$
\text{TF}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}
$$

其中 $f_{t,d}$ 是词语 $t$ 在文档 $d$ 中的原始出现次数，分母为文档总词数。TF衡量词语在单个文档中的重要性。

**2. 逆文档频率(Inverse Document Frequency)**：

$$
\text{IDF}(t, D) = \log \frac{|D|}{|\{d \in D : t \in d\}|}
$$

其中 $|D|$ 是语料库总文档数，分母是包含词语 $t$ 的文档数。IDF惩罚在多数文档中出现的高频词(如"the", "is")，提升区分性强的词语权重。

**3. TF-IDF最终得分**：

$$
\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)
$$

**本研究的TF-IDF配置**：

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=10000,      # 仅保留10,000个最重要的词汇
    ngram_range=(1, 2),      # 使用unigram + bigram
    min_df=5,                # 忽略出现少于5次的词
    max_df=0.8,              # 忽略出现在>80%文档中的高频词
    sublinear_tf=True,       # 使用对数TF: 1 + log(tf)
    use_idf=True,            # 启用IDF加权
    smooth_idf=True          # 平滑IDF避免除零
)
```

**关键设计决策**：

- **max_features=10,000**：平衡特征维度与信息保留
  - 覆盖99.2%的词汇出现次数
  - 避免113,964维全词汇表导致的过拟合和计算成本
- **ngram_range=(1, 2)**：捕捉局部词序信息
  - Unigram(单词)：如"excellent", "terrible"
  - Bigram(词对)：如"not good", "very bad"(关键否定和程度副词)
- **sublinear_tf=True**：使用 $1 + \log(\text{tf})$ 代替原始词频
  - 避免长文档中高频词主导向量
  - 压缩词频动态范围(如10次→2.3，100次→5.6)

**TF-IDF向量示例**：

对于评论"This movie is excellent! Not bad at all."，经过TF-IDF向量化后(简化示例)：

| 特征词 | TF | IDF | TF-IDF |
|--------|----|----|--------|
| excellent | 0.143 | 5.82 | 0.832 |
| movie | 0.143 | 1.24 | 0.177 |
| not bad | 0.143 | 4.56 | 0.652 |(bigram)
| is | 0.143 | 0.18 | 0.026 |

高情感强度词"excellent"和否定短语"not bad"获得高权重，而停用词"is"被IDF大幅降权。

### 3.2.2 SVM分类器设计

**支持向量机理论**：

SVM [Cortes & Vapnik, 1995] 是一种基于**最大间隔**(Maximum Margin)原则的二分类器，通过寻找最优超平面将不同类别样本分隔开。

**线性SVM的优化目标**：

$$
\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{n} \max(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b))
$$

其中：
- $\mathbf{w}$：超平面法向量(权重向量)
- $b$：偏置项(Bias)
- $C$：正则化参数，控制间隔最大化与误分类惩罚的平衡
- $y_i \in \{-1, +1\}$：类别标签
- $\mathbf{x}_i$：TF-IDF特征向量

**决策函数**：

$$
f(\mathbf{x}) = \text{sign}(\mathbf{w}^T \mathbf{x} + b)
$$

样本的预测类别为决策函数的符号(正类+1或负类-1)。

**为何SVM适合文本分类**：

1. **高维稀疏数据优势**：TF-IDF向量维度高(10,000)但稀疏(每条评论仅200-300个非零元素)，SVM在高维空间表现优异 [Joachims, 1998]
2. **泛化能力强**：最大间隔原则减少过拟合风险
3. **可解释性**：权重向量 $\mathbf{w}$ 直接反映特征重要性(如 $w_{\text{excellent}} = 3.28$ 表示该词对正类贡献大)

**超参数配置**：

```python
from sklearn.svm import LinearSVC

svm_model = LinearSVC(
    C=1.0,                   # 正则化强度(经验证集调优确定)
    max_iter=1000,           # 最大迭代次数
    random_state=42,         # 随机种子(可重现性)
    class_weight='balanced'  # 自动平衡类别权重(本数据集已平衡,实际不启用)
)
```

**核函数选择**：

本研究采用**线性核**(Linear Kernel)而非RBF核，基于以下考量：
- **文本数据线性可分性**：TF-IDF特征在高维空间通常线性可分 [Fan et al., 2008]
- **计算效率**：线性SVM训练复杂度 $O(n \times d)$，而RBF核为 $O(n^2)$
- **过拟合风险**：RBF核在高维稀疏数据上易过拟合

### 3.2.3 训练策略

**训练流程**：

1. **TF-IDF拟合**：在训练集上拟合TfidfVectorizer，构建10,000词词汇表和IDF权重
2. **特征转换**：将训练/验证/测试集文本转换为TF-IDF向量
3. **SVM训练**：使用LinearSVC在训练集TF-IDF向量上学习超平面参数 $\mathbf{w}, b$
4. **验证集调优**：通过网格搜索(Grid Search)在验证集上优化正则化参数 $C$
5. **测试集评估**：在测试集上计算最终性能指标

**计算复杂度分析**：

- **TF-IDF向量化**：$O(n \times l)$，其中 $n$ 为文档数，$l$ 为平均文档长度
- **SVM训练**：$O(n \times d \times k)$，其中 $d=10,000$ 为特征维度，$k$ 为迭代次数
- **预期训练时间**：< 1分钟(20,000训练样本)

---

## 3.3 深度学习方法：双向长短期记忆网络 (Deep Learning: BiLSTM)

### 3.3.1 循环神经网络与LSTM基础

**传统RNN的局限性**：

标准循环神经网络(Recurrent Neural Network, RNN) [Elman, 1990] 通过隐藏状态 $h_t$ 递归处理序列：

$$
h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)
$$

但RNN存在**梯度消失/爆炸**问题 [Bengio et al., 1994]：当序列较长时，早期时间步的梯度在反向传播中指数衰减(消失)或增长(爆炸)，导致无法学习长距离依赖。

**LSTM架构**：

长短期记忆网络(Long Short-Term Memory, LSTM) [Hochreiter & Schmidhuber, 1997] 通过**门控机制**(Gating Mechanism)解决梯度问题，引入三个门控制信息流动：

**1. 遗忘门(Forget Gate)**：决定从细胞状态 $C_{t-1}$ 中遗忘多少历史信息

$$
f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)
$$

**2. 输入门(Input Gate)**：决定当前输入 $x_t$ 中有多少信息加入细胞状态

$$
i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)
$$

$$
\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)
$$

**3. 输出门(Output Gate)**：控制细胞状态有多少输出到隐藏状态 $h_t$

$$
o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)
$$

**细胞状态更新**：

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

$$
h_t = o_t \odot \tanh(C_t)
$$

其中 $\sigma$ 为Sigmoid激活函数，$\odot$ 为逐元素乘法。

**LSTM优势**：细胞状态 $C_t$ 作为"信息高速公路"，通过加法操作更新(非乘法)，缓解梯度消失问题，使模型能学习长距离依赖(如"This movie, despite some flaws, is ultimately **excellent**"中跨越插入语的情感判断)。

### 3.3.2 双向LSTM架构

**双向性必要性**：

单向LSTM仅捕捉从左到右的上下文(如处理"not good"时，"not"影响"good")。但某些情感表达需要**双向上下文**：

- **后置否定**："The movie was good... **NOT!**"(否定词在情感词之后)
- **转折连词**："The acting was terrible, **but** the plot was excellent"(需要看到后文才能正确理解前文情感)

**BiLSTM原理** [Schuster & Paliwal, 1997]：

双向LSTM同时运行两个独立LSTM层：
- **前向LSTM** $\overrightarrow{LSTM}$：按正常顺序处理序列 $x_1, x_2, \dots, x_T$
- **后向LSTM** $\overleftarrow{LSTM}$：按逆序处理序列 $x_T, x_{T-1}, \dots, x_1$

每个时间步 $t$ 的隐藏状态由两个方向拼接而成：

$$
h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]
$$

**本研究的BiLSTM架构**：

```
输入层: [batch_size, seq_length] (词索引序列)
         ↓
嵌入层(Embedding): [batch_size, seq_length, 128] (词向量)
         ↓
BiLSTM层1: [batch_size, seq_length, 512] (2×256维隐藏状态)
         ↓
Dropout(0.5)
         ↓
BiLSTM层2: [batch_size, seq_length, 512]
         ↓
Dropout(0.5)
         ↓
取最后时间步: [batch_size, 512]
         ↓
全连接层(FC): [batch_size, 2] (正/负类logits)
         ↓
Softmax: [batch_size, 2] (概率分布)
```

**架构参数详解**：

| 参数 | 值 | 说明 |
|------|----|----|
| 词汇表大小 | 20,000 | 基于词频选取前20K词 |
| 嵌入维度 | 128 | 词向量维度(平衡表达力与计算成本) |
| LSTM隐藏维度 | 256 | 单向隐藏状态维度(双向共512) |
| LSTM层数 | 2 | 堆叠两层增强表达能力 |
| Dropout率 | 0.5 | 防止过拟合 |
| 序列最大长度 | 256 | 覆盖中位数+1标准差的评论 |
| 总参数量 | 4,937,730 | 约4.9M(主要在嵌入层和LSTM权重) |

**为何使用2层BiLSTM**：

- **单层不足**：难以捕捉复杂句法结构和长距离依赖
- **多层优势**：第一层学习低级特征(词级语义)，第二层学习高级特征(句子级情感)
- **深度限制**：3层以上易过拟合且训练困难(梯度消失风险增加)

### 3.3.3 词嵌入与训练策略

**词嵌入(Word Embedding)**：

与SVM的稀疏TF-IDF向量不同，BiLSTM使用**稠密词嵌入**将词汇映射到低维连续空间：

$$
\mathbf{e}_w = \text{Embedding}(w) \in \mathbb{R}^{128}
$$

**嵌入层实现**：

```python
import torch.nn as nn

self.embedding = nn.Embedding(
    num_embeddings=20000,  # 词汇表大小
    embedding_dim=128,     # 嵌入维度
    padding_idx=0          # <PAD> token索引
)
```

**随机初始化vs预训练嵌入**：

本研究采用**随机初始化** $\mathbf{e}_w \sim \mathcal{N}(0, 0.01)$，而非使用预训练词向量(如GloVe, Word2Vec)，原因：

1. **公平对比**：与BERT的预训练优势形成对照，展示预训练的价值
2. **任务适应性**：随机初始化的嵌入可完全适应IMDB领域(预训练向量可能在电影评论语料上不充分)
3. **实验设计**：隔离"预训练"这一变量，使BiLSTM与SVM同为"从零学习"的基线

**训练超参数**：

| 超参数 | 值 | 说明 |
|--------|----|----|
| 批大小(Batch Size) | 32 | 平衡内存与收敛速度 |
| 学习率(Learning Rate) | 0.001 | Adam优化器默认值 |
| 优化器 | Adam | 自适应学习率,收敛快 |
| 损失函数 | CrossEntropyLoss | 二分类标准损失 |
| 最大Epoch数 | 10 | 通常3-5轮收敛 |
| 早停耐心(Patience) | 3 | 验证集损失连续3轮不降则停止 |
| 梯度裁剪 | max_norm=1.0 | 防止梯度爆炸 |

**训练流程**：

```python
for epoch in range(num_epochs):
    for batch in train_loader:
        # 前向传播
        outputs = model(batch['input_ids'])
        loss = criterion(outputs, batch['labels'])
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪(关键!)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 参数更新
        optimizer.step()
    
    # 验证集评估
    val_loss = evaluate(model, val_loader)
    
    # 早停检查
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(model)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break  # 触发早停
```

**计算复杂度分析**：

- **每层LSTM前向传播**：$O(T \times d^2)$，其中 $T$ 为序列长度，$d$ 为隐藏维度
- **总训练时间复杂度**：$O(E \times N \times T \times d^2)$，其中 $E$ 为Epoch数，$N$ 为训练样本数
- **预期训练时间**：2-3分钟/Epoch(RTX 5070 Ti GPU)，总计约15-20分钟

---

## 3.4 预训练语言模型：BERT (Pre-trained Language Model: BERT)

### 3.4.1 Transformer架构基础

**从RNN到Transformer的范式转变**：

BERT基于**Transformer架构** [Vaswani et al., 2017]，完全抛弃循环结构，通过**自注意力机制**(Self-Attention)并行处理序列：

**自注意力机制原理**：

对于输入序列 $X = [x_1, x_2, \dots, x_n]$，自注意力计算每个位置与所有其他位置的关联性：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

其中：
- $Q = XW_Q$：查询(Query)矩阵
- $K = XW_K$：键(Key)矩阵
- $V = XW_V$：值(Value)矩阵
- $d_k$：缩放因子(防止softmax梯度消失)

**多头注意力(Multi-Head Attention)**：

BERT使用12个并行的注意力头，每个头关注不同的语言学模式(如句法、语义、情感)：

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_{12}) W_O
$$

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

**Transformer Encoder层**：

每个Encoder层由两个子层组成，均使用残差连接和层归一化：

1. **多头自注意力子层**：
   $$
   \text{Output}_1 = \text{LayerNorm}(X + \text{MultiHead}(X, X, X))
   $$

2. **前馈神经网络子层**(FFN)：
   $$
   \text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2
   $$
   $$
   \text{Output}_2 = \text{LayerNorm}(\text{Output}_1 + \text{FFN}(\text{Output}_1))
   $$

**Transformer优势**：

1. **并行化**：自注意力可并行计算所有位置(RNN必须顺序处理)，训练速度快10-100倍
2. **长距离依赖**：任意两个位置直接连接(RNN需要逐步传递信息)
3. **可解释性**：注意力权重可视化为第6章核心研究内容

### 3.4.2 BERT模型架构

**BERT-base-uncased规格**：

本研究使用**BERT-base-uncased** [Devlin et al., 2019]，配置如下：

| 参数 | 值 | 说明 |
|------|----|----|
| Transformer层数 | 12 | Encoder堆叠深度 |
| 隐藏维度 $d_{\text{model}}$ | 768 | 每个token的表示维度 |
| 注意力头数 | 12 | 每层多头注意力头数 |
| FFN中间维度 | 3072 | 前馈网络隐藏层大小(4× $d_{\text{model}}$) |
| 最大序列长度 | 512 | 最大输入token数 |
| 词汇表大小 | 30,522 | WordPiece词汇表 |
| 总参数量 | 110M | 约1.1亿参数 |

**BERT的关键创新**：

**1. 双向预训练**：

与GPT的单向语言模型不同，BERT通过**掩码语言模型**(Masked Language Model, MLM)实现双向上下文建模：

- 随机遮盖15%的输入token(替换为`[MASK]`)
- 模型预测被遮盖的原始token
- 强制模型同时利用左右上下文：

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in \text{masked}} \log P(x_i | x_{\backslash i})
$$

**2. 下一句预测**(Next Sentence Prediction, NSP)：

预训练时学习句子间关系(50%概率为连续句子，50%为随机句子)，用于句子对任务(如问答、蕴含)。

**3. WordPiece分词**：

BERT使用WordPiece算法 [Wu et al., 2016] 将词拆解为子词单元，解决OOV(Out-of-Vocabulary)问题：

- "unbelievable" → ["un", "##believable"]
- "最终词汇表30,522个子词"覆盖几乎所有英文文本

**BERT输入表示**：

每个token的最终输入嵌入由三部分相加：

$$
\mathbf{e}_{\text{input}} = \mathbf{e}_{\text{token}} + \mathbf{e}_{\text{position}} + \mathbf{e}_{\text{segment}}
$$

- **Token Embedding**：WordPiece嵌入
- **Position Embedding**：位置编码(学习式，非正弦)
- **Segment Embedding**：区分句子A/B(情感分类任务不使用)

### 3.4.3 微调策略(Fine-tuning)

**预训练-微调范式**：

BERT采用**迁移学习**(Transfer Learning)范式 [Pan & Yang, 2010]：

1. **预训练阶段**：在大规模无标注语料(BooksCorpus 8亿词 + English Wikipedia 25亿词)上学习通用语言表示
2. **微调阶段**：在目标任务(IMDB情感分类)的标注数据上调整参数

**情感分类微调架构**：

```
输入: "[CLS] This movie is excellent! [SEP]"
        ↓
WordPiece分词: [101, 2023, 3185, 2003, 6581, 999, 102]
        ↓
BERT Encoder (12层): [batch, seq_len, 768]
        ↓
提取[CLS] token表示: [batch, 768]
        ↓
分类器(Linear + Dropout): [batch, 2]
        ↓
Softmax: P(正面), P(负面)
```

**关键设计**：使用特殊token `[CLS]`(Classification Token)的最终隐藏状态作为整个序列的聚合表示，输入简单线性分类器：

$$
\mathbf{h}_{\text{[CLS]}} = \text{BERT}(\text{input})_{[CLS]}
$$

$$
P(y | \text{input}) = \text{softmax}(\mathbf{h}_{\text{[CLS]}} W + b)
$$

**微调超参数**：

| 超参数 | 值 | 推荐依据 |
|--------|----|----|
| 批大小 | 16 | GPU内存限制(RTX 5070 Ti 16GB) |
| 学习率 | 2e-5 | BERT论文推荐值(远小于从零训练) |
| 预热步数(Warmup) | 10% | 线性预热稳定训练 |
| Epoch数 | 3 | 预训练模型快速收敛,3轮足够 |
| 最大序列长度 | 512 | BERT上限 |
| 权重衰减 | 0.01 | L2正则化防止过拟合 |
| 学习率调度 | Linear Decay | 训练后期降低学习率 |

**AdamW优化器**：

使用AdamW [Loshchilov & Hutter, 2019] 代替标准Adam，正确处理权重衰减：

```python
from transformers import AdamW, get_linear_schedule_with_warmup

optimizer = AdamW(
    model.parameters(),
    lr=2e-5,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)

# 学习率调度器
total_steps = len(train_loader) * num_epochs
warmup_steps = int(0.1 * total_steps)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)
```

**学习率调度可视化**：

- **0-10%步数**：线性预热从0到2e-5(避免初期大梯度破坏预训练权重)
- **10-100%步数**：线性衰减至0(渐进式收敛)

**计算成本**：

- **每轮训练时间**：约40分钟(20,000样本, batch=16)
- **总训练时间**：约2小时(3 Epochs)
- **GPU内存占用**：约10GB(模型4GB + 梯度4GB + 激活值2GB)

---

## 3.5 评估指标体系 (Evaluation Metrics)

### 3.5.1 分类性能指标

本研究采用五种互补的评估指标全面衡量模型性能：

**1. 准确率(Accuracy)**：

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

- **适用性**：IMDB数据集类别平衡(50%:50%)，准确率无偏
- **局限性**：无法区分正类/负类的不同错误代价

**2. 精确率(Precision)**：

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

衡量预测为正类的样本中真正为正类的比例(控制假阳性)。

**3. 召回率(Recall)**：

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

衡量所有真实正类样本中被正确识别的比例(控制假阴性)。

**4. F1分数(F1-Score)**：

$$
F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

Precision和Recall的调和平均数，综合考虑两类错误。

**5. ROC-AUC(曲线下面积)**：

ROC曲线以假阳性率(FPR)为横轴，真阳性率(TPR)为纵轴：

$$
\text{TPR} = \frac{TP}{TP + FN}, \quad \text{FPR} = \frac{FP}{FP + TN}
$$

AUC值表示模型将随机正样本排序高于随机负样本的概率，范围[0,1]，0.5为随机猜测，1.0为完美分类。

**指标选择原则**：

- **主要指标**：Accuracy(总体性能), F1-Score(平衡指标)
- **辅助指标**：ROC-AUC(阈值无关性能), Precision/Recall(细粒度错误分析)

### 3.5.2 统计显著性检验

为科学验证模型间性能差异是否显著(非随机波动)，采用**McNemar检验** [McNemar, 1947]：

**McNemar检验原理**：

对于两个分类器A和B在同一测试集上的预测结果，构建2×2列联表：

|        | B正确 | B错误 |
|--------|-------|-------|
| A正确  | a     | b     |
| A错误  | c     | d     |

零假设 $H_0$：两个模型性能相等($b = c$)

检验统计量：

$$
\chi^2 = \frac{(|b - c| - 1)^2}{b + c}
$$

在 $H_0$ 下服从自由度为1的 $\chi^2$ 分布。当 $\chi^2 > 3.84$ 时，拒绝 $H_0$($p < 0.05$，显著)；$\chi^2 > 10.83$ 时，$p < 0.001$(极其显著)。

**应用示例**：

比较BERT vs SVM在测试集2,500样本的结果：

|        | SVM正确 | SVM错误 |
|--------|---------|---------|
| BERT正确  | 2,145   | 181     |
| BERT错误  | 46      | 128     |

$$
\chi^2 = \frac{(|181 - 46| - 1)^2}{181 + 46} = \frac{134^2}{227} = 79.18
$$

$p \ll 0.001$，BERT显著优于SVM。

### 3.5.3 效率指标

除性能指标外，本研究记录以下效率指标以评估实用性：

**1. 训练时间**：

- **定义**：完成模型训练(直到收敛或达到最大Epoch)的总GPU/CPU时间
- **测量**：Python `time.time()` 记录秒级时间戳

**2. 推理速度**：

- **定义**：单个样本的平均预测时间(毫秒)
- **测量**：在测试集上批量推理(batch=1)取平均

**3. 模型大小**：

- **定义**：保存的模型文件磁盘占用(MB)
- **测量**：`os.path.getsize(model_path)`

**4. GPU内存占用**：

- **定义**：训练时的峰值GPU显存使用(GB)
- **测量**：`torch.cuda.max_memory_allocated()`

**效率-性能权衡分析**：

第5章将综合性能指标与效率指标，分析Pareto前沿(如SVM训练快但精度低，BERT精度高但训练慢)，为实际应用场景提供模型选择建议。

---

## 3.6 本章小结 (Chapter Summary)

本章系统阐述了IMDB情感分类任务的完整方法论框架，涵盖数据集分析、三类模型理论基础、训练策略及评估体系：

**主要贡献**：

1. **数据集深度分析**：揭示IMDB数据集的统计特性(长尾分布、Zipf定律)及其对模型设计的影响(如BERT的512 Token限制导致5%评论截断)

2. **方法论对比框架**：建立三类方法的系统性对比维度
   - **特征工程**：TF-IDF(稀疏高维) vs 词嵌入(稠密低维) vs WordPiece(子词单元)
   - **序列建模**：无(SVM) vs 循环(BiLSTM) vs 自注意力(BERT)
   - **知识来源**：任务内学习(SVM/BiLSTM) vs 大规模预训练(BERT)

3. **理论与实践结合**：所有方法论细节(如梯度裁剪、学习率调度、早停策略)均提供数学公式和代码实现，确保可重现性

4. **可解释性铺垫**：特别强调BERT的多头注意力机制和BiLSTM的门控结构，为第6章的可解释性分析(注意力可视化、LIME/SHAP)奠定理论基础

**方法论亮点**：

- **公平对比保证**：统一的数据划分、随机种子、评估指标
- **工程优化**：梯度裁剪、早停、混合精度训练(可选)提升训练稳定性
- **统计严谨性**：McNemar检验确保结论的科学性(而非依赖点估计)

**承上启下**：

- **承接第3章**：方法论→实现→实验
- **衔接第5章**：理论预测→实证验证(如"BERT因预训练应优于BiLSTM"将在实验中验证)
- **铺垫第6章**：Transformer架构→注意力机制→可解释性分析

**本章图表清单**：

- 图3-1：IMDB评论长度分布直方图(展示右偏长尾)
- 图3-2：TF-IDF特征空间可视化(t-SNE降维)
- 图3-3：BiLSTM架构图(详细标注门控单元)
- 图3-4：Transformer Encoder层结构(多头注意力+FFN)
- 图3-5：BERT微调架构图(预训练→情感分类头)
- 表3-1：三类模型架构对比表(参数量、计算复杂度、训练时间)
- 表3-2：超参数配置汇总表(SVM/BiLSTM/BERT所有超参数)

通过本章建立的方法论框架，第5章将展示实验结果并验证理论假设，第6章将深入分析BERT的可解释性机制。

---

**本章参考文献**：

[Bengio et al., 1994] Yoshua Bengio, Patrice Simard, and Paolo Frasconi. Learning long-term dependencies with gradient descent is difficult. IEEE Transactions on Neural Networks, 5(2):157–166, 1994.

[Cortes & Vapnik, 1995] Corinna Cortes and Vladimir Vapnik. Support-vector networks. Machine Learning, 20(3):273–297, 1995.

[Devlin et al., 2019] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. BERT: Pre-training of deep bidirectional transformers for language understanding. In NAACL-HLT, pages 4171–4186, 2019.

[Elman, 1990] Jeffrey L Elman. Finding structure in time. Cognitive Science, 14(2):179–211, 1990.

[Fan et al., 2008] Rong-En Fan, Kai-Wei Chang, Cho-Jui Hsieh, Xiang-Rui Wang, and Chih-Jen Lin. LIBLINEAR: A library for large linear classification. Journal of Machine Learning Research, 9:1871–1874, 2008.

[Goldberg, 2017] Yoav Goldberg. Neural network methods for natural language processing. Synthesis Lectures on Human Language Technologies, 10(1):1–309, 2017.

[Goodfellow et al., 2016] Ian Goodfellow, Yoshua Bengio, and Aaron Courville. Deep Learning. MIT Press, 2016.

[Hochreiter & Schmidhuber, 1997] Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural Computation, 9(8):1735–1780, 1997.

[Joachims, 1998] Thorsten Joachims. Text categorization with support vector machines: Learning with many relevant features. In European Conference on Machine Learning, pages 137–142, 1998.

[Loshchilov & Hutter, 2019] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In ICLR, 2019.

[Maas et al., 2011] Andrew L Maas, Raymond E Daly, Peter T Pham, Dan Huang, Andrew Y Ng, and Christopher Potts. Learning word vectors for sentiment analysis. In ACL-HLT, pages 142–150, 2011.

[McNemar, 1947] Quinn McNemar. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2):153–157, 1947.

[Pan & Yang, 2010] Sinno Jialin Pan and Qiang Yang. A survey on transfer learning. IEEE Transactions on Knowledge and Data Engineering, 22(10):1345–1359, 2010.

[Salton & Buckley, 1988] Gerard Salton and Christopher Buckley. Term-weighting approaches in automatic text retrieval. Information Processing & Management, 24(5):513–523, 1988.

[Schuster & Paliwal, 1997] Mike Schuster and Kuldip K Paliwal. Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing, 45(11):2673–2681, 1997.

[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In NeurIPS, pages 5998–6008, 2017.

[Wu et al., 2016] Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V Le, Mohammad Norouzi, Wolfgang Macherey, Maxim Krikun, Yuan Cao, Qin Gao, Klaus Macherey, et al. Google's neural machine translation system: Bridging the gap between human and machine translation. arXiv preprint arXiv:1609.08144, 2016.

[Zipf, 1949] George Kingsley Zipf. Human Behavior and the Principle of Least Effort. Addison-Wesley Press, 1949.
