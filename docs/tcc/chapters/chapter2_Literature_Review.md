# 第2章 文献综述 (Literature Review)

> **本章概要**：本章系统回顾情感分析领域的技术发展历程，从基于词典的传统
> 方法到深度学习时代，再到预训练大模型的范式转变。重点综述深度学习在自然
> 语言处理中的应用、预训练语言模型的革命性突破，以及模型可解释性研究的
> 最新进展，为本研究的方法论选择提供理论基础。

---

## 2.0 引言 (Introduction)

情感分析（Sentiment Analysis）作为自然语言处理（Natural Language Processing, NLP）的核心任务之一，旨在从文本中自动识别和提取主观情感信息。自2000年代初期以来，情感分析技术经历了从**基于规则的方法**（Rule-based Methods）到**传统机器学习**（Traditional Machine Learning）、再到**深度学习**（Deep Learning）、最终到**预训练大模型**（Pre-trained Large Models）的范式演进 [Pang & Lee, 2008]。

本章系统回顾情感分析领域的关键技术发展，重点关注四个核心主题：

1. **情感分析方法演进**（§2.1）：从词典方法到深度学习的技术发展轨迹
2. **深度学习在NLP中的应用**（§2.2）：词嵌入、RNN/LSTM、注意力机制的突破
3. **预训练模型革命**（§2.3）：Transformer架构、BERT系列模型的兴起
4. **模型可解释性研究**（§2.4）：注意力分析、LIME/SHAP、可信AI的研究现状

通过系统梳理这些技术发展脉络，本章为第3章的方法论选择和第6章的可解释性分析提供理论基础和文献支撑。

---

## 2.1 情感分析方法演进 (Evolution of Sentiment Analysis Methods)

### 2.1.1 早期方法：基于词典与规则 (Lexicon-based and Rule-based Methods)

情感分析的早期研究主要依赖于**情感词典**（Sentiment Lexicons）和**手工规则**（Hand-crafted Rules）。代表性工作包括：

- **情感词典构建**：SentiWordNet [Baccianella et al., 2010]、VADER [Hutto & Gilbert, 2014]等词典为每个词汇赋予极性分数（positive/negative/neutral）
- **规则驱动方法**：通过识别否定词（如"not"）、增强词（如"very"）、对比连词（如"but"）来调整句子极性

**优势**：
- ✅ 高度可解释（直接追溯到情感词和语法规则）
- ✅ 无需标注数据（词典可复用）
- ✅ 领域知识可直接融入规则

**局限性**：
- ❌ 难以处理复杂语言现象（讽刺、隐喻、上下文依赖）
- ❌ 词典构建成本高且领域迁移性差
- ❌ 性能受限于规则覆盖度（通常准确率<75%）

### 2.1.2 传统机器学习时代 (Traditional Machine Learning Era)

**2002-2012年**，机器学习方法开始主导情感分析研究。Pang等人[2002]的开创性工作首次将**朴素贝叶斯**（Naive Bayes）、**支持向量机**（SVM）、**最大熵**（Maximum Entropy）等分类器应用于影评情感分类，在Stanford影评数据集上达到82.9%准确率。

**特征工程范式**：

1. **词袋模型**（Bag-of-Words, BoW）：
   - Unigram/Bigram/N-gram特征提取
   - TF-IDF加权方案 [Salton & Buckley, 1988]
   
2. **语言学特征**（Linguistic Features）：
   - 词性标注（POS tagging）
   - 句法依存关系（Syntactic Dependencies）
   - 否定作用域识别（Negation Scope Detection）

3. **情感特征**（Sentiment-specific Features）：
   - 情感词频统计
   - 极性转换模式（polarity shifting patterns）

**代表性模型**：

| 模型 | 特点 | 性能范围 | 参考文献 |
|------|------|----------|----------|
| **Naive Bayes** | 基于条件独立假设，计算高效 | 75-80% | [Pang et al., 2002] |
| **SVM** | 最大间隔分类器，泛化能力强 | 82-88% | [Pang & Lee, 2004] |
| **逻辑回归** | 概率输出，易于解释 | 80-85% | [Fan et al., 2008] |
| **随机森林** | 集成学习，特征重要性可视化 | 83-87% | [Breiman, 2001] |

**关键贡献**：

- **数据集建设**：IMDB数据集 [Maas et al., 2011]、Stanford Sentiment Treebank [Socher et al., 2013]成为标准评测基准
- **跨领域迁移学习**：Blitzer等人[2007]提出结构对应学习（Structural Correspondence Learning, SCL）解决领域适应问题
- **方面级情感分析**（Aspect-based Sentiment Analysis）：从文档级、句子级扩展到方面级细粒度分析 [Hu & Liu, 2004]

**局限性**：

- ❌ 特征工程依赖领域专家知识
- ❌ BoW模型丢失词序和语义信息
- ❌ 难以捕捉长距离依赖关系

---

## 2.2 深度学习在NLP中的应用 (Deep Learning for NLP)

### 2.2.1 词嵌入革命 (Word Embedding Revolution)

**2013年**，Mikolov等人提出**Word2Vec** [Mikolov et al., 2013]，标志着分布式语义表示（Distributed Representations）的突破。核心思想基于**分布假设**（Distributional Hypothesis）："相似上下文的词具有相似语义"。

**Word2Vec模型架构**：

1. **CBOW**（Continuous Bag-of-Words）：用上下文词预测中心词
   
   $$
   p(w_t | w_{t-n}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+n})
   $$

2. **Skip-gram**：用中心词预测上下文词（在情感分析中表现更好）
   
   $$
   p(w_{t+j} | w_t), \quad j \in [-n, n], j \neq 0
   $$

**后续改进**：

- **GloVe** [Pennington et al., 2014]：结合全局词共现矩阵和局部上下文窗口
- **FastText** [Bojanowski et al., 2017]：子词嵌入（subword embeddings）处理未登录词（OOV）

**对情感分析的影响**：

- ✅ 将词表示从高维稀疏one-hot向量压缩到低维稠密向量（通常300维）
- ✅ 语义相似词在嵌入空间中距离接近（如"excellent"和"outstanding"）
- ✅ 可在大规模无标注语料（如Wikipedia）上预训练，迁移到下游任务

### 2.2.2 循环神经网络与LSTM (RNN and LSTM)

**循环神经网络**（Recurrent Neural Networks, RNN）通过隐状态（hidden state）捕捉序列信息，自然适合文本处理。但原始RNN面临**梯度消失/爆炸**问题 [Bengio et al., 1994]。

**LSTM突破**：

Hochreiter和Schmidhuber [1997]提出**长短期记忆网络**（Long Short-Term Memory, LSTM），通过**门控机制**（gating mechanisms）解决长距离依赖问题：

$$
\begin{aligned}
f_t &= \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad \text{(遗忘门 Forget Gate)} \\
i_t &= \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{(输入门 Input Gate)} \\
\tilde{C}_t &= \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) \quad \text{(候选值 Candidate)} \\
C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \quad \text{(细胞状态 Cell State)} \\
o_t &= \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{(输出门 Output Gate)} \\
h_t &= o_t \odot \tanh(C_t) \quad \text{(隐状态 Hidden State)}
\end{aligned}
$$

**双向LSTM**（BiLSTM）[Schuster & Paliwal, 1997]：

- **前向LSTM**：从左到右扫描文本 $\overrightarrow{h}_t$
- **后向LSTM**：从右到左扫描文本 $\overleftarrow{h}_t$
- **最终表示**：拼接双向隐状态 $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$

**在情感分析中的应用**：

- Tang等人[2015]提出**Target-dependent LSTM**，在方面级情感分析中达到SOTA
- Wang等人[2016]提出**Attention-based LSTM**，通过注意力权重突出关键情感词
- 典型性能：在IMDB数据集上准确率达88-91% [Maas et al., 2011]

**局限性**：

- ❌ 顺序计算导致训练速度慢（无法并行化）
- ❌ 即使使用LSTM，超长序列（>500词）仍存在梯度问题
- ❌ 隐状态容量有限，难以建模复杂全局依赖

### 2.2.3 卷积神经网络的应用 (CNN for Text Classification)

Kim [2014]证明简单的**卷积神经网络**（Convolutional Neural Networks, CNN）在句子分类任务上表现优异：

- 使用多尺度卷积核（如3-gram、4-gram、5-gram）捕捉局部n-gram模式
- 通过最大池化（max-pooling）提取最显著特征
- 训练速度快于RNN（可并行化），在短文本分类中性能接近LSTM

---

## 2.3 预训练模型革命 (Pre-trained Model Revolution)

### 2.3.1 Transformer架构突破 (Transformer Architecture)

**2017年**，Vaswani等人提出**Transformer** [Vaswani et al., 2017]，彻底改变NLP研究范式。核心创新为**自注意力机制**（Self-Attention Mechanism），完全抛弃循环结构和卷积结构。

**自注意力机制原理**：

对于输入序列 $X = [x_1, x_2, \ldots, x_n]$，通过线性变换得到Query、Key、Value矩阵：

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

**Scaled Dot-Product Attention**计算注意力权重：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

其中 $d_k$ 为Key向量维度（通常为64），除以 $\sqrt{d_k}$ 防止softmax梯度过小。

**多头注意力**（Multi-Head Attention）：

并行计算 $h$ 组注意力（BERT-base使用12头），捕捉不同语义关系：

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O
$$

$$
\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

**Transformer优势**：

- ✅ **并行化计算**：所有位置同时处理，训练速度快10-100倍
- ✅ **长距离依赖建模**：任意两个词之间的路径长度为O(1)（RNN为O(n)）
- ✅ **可解释性潜力**：注意力权重可视化揭示模型关注模式

### 2.3.2 BERT系列模型 (BERT Family Models)

**BERT的诞生**：

Devlin等人[2019]提出**BERT**（Bidirectional Encoder Representations from Transformers），在11项NLP任务上刷新SOTA记录。三大核心创新：

1. **双向预训练**（Bidirectional Pre-training）：
   - 区别于GPT的单向语言模型（只看左侧上文）
   - 同时利用左侧和右侧上下文信息

2. **掩码语言模型**（Masked Language Model, MLM）：
   - 随机遮盖15%的输入token
   - 模型预测被遮盖词，强制学习双向表示
   
   $$
   \mathcal{L}_{\text{MLM}} = -\mathbb{E}_{x \sim \mathcal{D}} \log P(x_i | x_{\backslash i})
   $$

3. **下一句预测**（Next Sentence Prediction, NSP）：
   - 预测句子B是否为句子A的下一句
   - 帮助理解句子间关系（但后续研究表明NSP作用有限 [Liu et al., 2019]）

**BERT-base架构规格**：

- **层数**：12个Transformer编码器层
- **隐藏维度**：768
- **注意力头数**：12（每头64维）
- **参数量**：110M
- **预训练语料**：BooksCorpus (800M词) + English Wikipedia (2500M词)

**在情感分析中的性能飞跃**：

| 数据集 | 传统方法 (SVM) | LSTM | BERT | 提升幅度 |
|--------|----------------|------|------|----------|
| IMDB | 87-88% | 89-90% | **93-94%** | +5-6% |
| SST-2 | 85% | 87-88% | **93.5%** | +8.5% |
| Yelp | 90% | 91% | **95.6%** | +5.6% |

**BERT改进版本**：

1. **RoBERTa** [Liu et al., 2019]：
   - 移除NSP任务
   - 更大batch size（8K vs 256）
   - 更长预训练时间（500K步 vs 100K步）
   - 动态掩码（每次epoch改变掩码位置）
   - **结果**：在多数任务上超越BERT 1-2%

2. **DistilBERT** [Sanh et al., 2019]：
   - 知识蒸馏（Knowledge Distillation）压缩BERT
   - 保留97%性能，但参数减少40%（66M），速度提升60%
   - 适合资源受限场景（移动设备、实时系统）

3. **ALBERT** [Lan et al., 2020]：
   - 参数共享（跨层共享权重）
   - 句子顺序预测（SOP）替代NSP
   - 参数量减少89%，性能略有提升

### 2.3.3 预训练-微调范式 (Pre-training and Fine-tuning Paradigm)

**两阶段学习范式**：

1. **预训练阶段**（Pre-training）：
   - 在大规模无标注语料上自监督学习（MLM、NSP等任务）
   - 学习通用语言表示（词法、句法、语义知识）
   - 一次预训练，多任务复用

2. **微调阶段**（Fine-tuning）：
   - 在下游任务的标注数据上监督学习
   - 添加任务特定分类层（如情感分类的线性层）
   - 端到端训练（整个模型参数都更新）

**微调策略**（以BERT情感分类为例）：

- **分类头设计**：使用[CLS] token的最终隐状态 $h_{\text{[CLS]}}$ 通过线性层分类
  
  $$
  \mathbf{y} = \text{softmax}(W \cdot h_{\text{[CLS]}} + b)
  $$

- **超参数设置**：
  - 学习率：2e-5（远小于从头训练的1e-3）
  - Batch size：16或32
  - Epochs：2-4（过度微调会导致遗忘预训练知识）

- **优化器**：AdamW [Loshchilov & Hutter, 2019]（解耦权重衰减的Adam变体）

**预训练模型的优势**：

- ✅ **少样本学习能力**：即使只有1000条标注数据，也能达到90%以上准确率
- ✅ **泛化能力**：预训练获得的语言知识可迁移到不同领域/任务
- ✅ **端到端优化**：特征提取和分类器联合优化，避免误差传播

---

## 2.4 模型可解释性研究 (Research on Model Interpretability)

### 2.4.1 可解释性的定义与分类 (Definition and Taxonomy of Interpretability)

**可解释性定义**：

Lipton [2018]将可解释性定义为"人类能够理解模型决策依据的程度"。Doshi-Velez和Kim [2017]进一步提出三层定义：

1. **透明性**（Transparency）：模型本身可被人类理解（如线性模型、决策树）
2. **事后解释**（Post-hoc Interpretability）：通过外部方法解释黑箱模型（如LIME、SHAP）
3. **功能性透明**（Functional Transparency）：理解模型如何将输入映射到输出

**可解释性方法分类**：

Guidotti等人[2018]提出系统性分类框架：

| 维度 | 类别 | 代表方法 |
|------|------|----------|
| **解释范围** | 全局解释（Global） | 特征重要性排序、规则提取 |
|  | 局部解释（Local） | LIME、SHAP、反事实解释 |
| **模型依赖** | 模型特定（Model-specific） | 注意力可视化、梯度分析 |
|  | 模型无关（Model-agnostic） | LIME、SHAP、扰动分析 |
| **解释形式** | 特征重要性（Feature Importance） | SHAP值、注意力权重 |
|  | 规则提取（Rule Extraction） | 决策树近似、逻辑规则 |
|  | 样本导向（Example-based） | 原型样本、对抗样本 |

### 2.4.2 注意力机制的可解释性 (Interpretability of Attention Mechanisms)

**注意力即解释假设**（Attention as Explanation Hypothesis）：

Bahdanau等人[2015]提出注意力机制后，许多研究者假设"注意力权重反映了模型决策的重要性"。例如，在情感分析中，高注意力权重应集中在情感词上。

**争议与批判**：

Jain和Wallace [2019]通过实验挑战这一假设，发现：

1. **注意力与梯度不一致**：高注意力权重的词，其梯度不一定大
2. **反事实测试失败**：修改注意力权重分布，模型预测不一定改变
3. **多种注意力分布产生相同输出**：存在多个"最优"注意力模式

Wiegreffe和Pinter [2019]提出辩护观点：

- ✅ 注意力提供**充分但非必要**的解释（sufficient but not necessary）
- ✅ 多头注意力中，不同头捕捉不同语言现象
- ✅ 需结合其他方法（如LIME、SHAP）交叉验证

**BERT注意力分析**：

Clark等人[2019]系统分析BERT-base的144个注意力头（12层×12头），发现：

- **浅层**（1-4层）：关注**位置和句法**（如相邻词、标点符号）
- **中层**（5-8层）：关注**语法结构**（如主谓关系、修饰关系）
- **深层**（9-12层）：关注**语义相关性**（如共指、长距离依赖）

**特殊模式**：

- **[SEP] attention**：某些头专注于[SEP] token，可能用于句子级别表示
- **Broad attention**：某些头对所有词赋予均匀权重，可能捕捉全局信息
- **Focused attention**：某些头高度集中在少数关键词（如情感词、否定词）

### 2.4.3 LIME与局部可解释性 (LIME and Local Interpretability)

**LIME原理**：

Ribeiro等人[2016]提出**LIME**（Local Interpretable Model-agnostic Explanations），核心思想是：

> 在预测样本 $x$ 的**局部邻域**内，用**可解释模型**（如线性模型）近似**复杂黑箱模型**。

**算法流程**：

1. **生成扰动样本**：对输入文本随机删除词汇，生成 $N$ 个邻域样本
   
   $$
   x' \sim \pi_x(x') = \exp\left(-\frac{d(x, x')^2}{\sigma^2}\right)
   $$
   
   其中 $d(x, x')$ 为样本距离（如Jaccard距离），$\pi_x$ 为邻域核函数

2. **黑箱模型预测**：对所有邻域样本计算预测概率 $f(x')$

3. **训练可解释模型**：学习线性模型 $g$ 最小化加权损失
   
   $$
   \xi(x) = \arg\min_{g \in \mathcal{G}} \mathcal{L}(f, g, \pi_x) + \Omega(g)
   $$
   
   其中 $\mathcal{L}$ 为损失函数（如均方误差），$\Omega(g)$ 为复杂度惩罚（鼓励稀疏解）

4. **提取特征权重**：线性模型系数即为词汇对预测的贡献度

**在情感分析中的应用**：

- 识别对正/负预测贡献最大的词汇（如"excellent" → 正面，"terrible" → 负面）
- 揭示模型依赖的上下文模式（如"not good"中"not"的否定作用）

**局限性**：

- ❌ 邻域定义敏感性：扰动策略影响解释质量
- ❌ 计算成本高：每个样本需要数千次模型推理
- ❌ 线性近似假设：复杂决策边界可能无法用线性模型刻画

### 2.4.4 SHAP与博弈论解释 (SHAP and Game-theoretic Explanation)

**SHAP理论基础**：

Lundberg和Lee [2017]提出**SHAP**（SHapley Additive exPlanations），基于博弈论中的**Shapley值** [Shapley, 1953]。核心思想：

> 特征 $i$ 的贡献是其在所有可能**特征联盟**（coalitions）中的**平均边际贡献**。

**Shapley值定义**：

对于特征集 $F = \{1, 2, \ldots, p\}$ 和价值函数 $v(S)$（特征子集 $S$ 的模型输出），特征 $i$ 的Shapley值为：

$$
\phi_i = \sum_{S \subseteq F \backslash \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} \left[ v(S \cup \{i\}) - v(S) \right]
$$

**SHAP统一框架**：

SHAP证明满足三个公理（局部准确性、缺失性、一致性）的唯一解释方法是Shapley值。SHAP值满足：

$$
f(x) = \phi_0 + \sum_{i=1}^{p} \phi_i
$$

即模型输出可分解为各特征贡献之和（加性可解释性）。

**针对深度学习的优化算法**：

- **DeepSHAP** [Lundberg & Lee, 2017]：利用反向传播计算SHAP值，速度快100-1000倍
- **GradientSHAP**：结合积分梯度（Integrated Gradients）和Shapley值
- **KernelSHAP**：适用于任意黑箱模型的模型无关方法

**在BERT情感分析中的应用**：

- 量化每个token对情感预测的精确贡献值（正/负）
- 识别关键情感词、否定词、修饰词的作用
- 揭示上下文交互效应（如"but"前后情感反转）

**SHAP的优势**：

- ✅ **理论保证**：唯一满足公平性公理的归因方法
- ✅ **全局一致性**：所有样本的SHAP值可汇总为全局特征重要性
- ✅ **加性可解释**：贡献值可直接相加，符合人类直觉

**局限性**：

- ❌ 计算成本极高：精确计算需要 $O(2^p)$ 次模型评估
- ❌ 近似算法引入误差：DeepSHAP等方法的近似质量依赖参考分布选择
- ❌ 对抗样本脆弱性：扰动输入可能导致SHAP值剧烈变化 [Slack et al., 2020]

### 2.4.5 可解释性的挑战与争议 (Challenges and Debates in Interpretability)

**评估可解释性的困境**：

Doshi-Velez和Kim [2017]指出，目前缺乏公认的可解释性评估标准。提出三层评估框架：

1. **应用导向评估**（Application-grounded Evaluation）：让领域专家在实际任务中评估解释质量
2. **人类导向评估**（Human-grounded Evaluation）：设计简化任务，让非专家评估解释可理解性
3. **功能导向评估**（Functionally-grounded Evaluation）：定义形式化代理指标（如稀疏性、一致性）

**解释方法的不一致性**：

Neely等人[2021]发现，不同解释方法（注意力、LIME、SHAP、梯度）在同一模型上给出的重要特征排序**相关性低于0.5**，引发对解释可信度的质疑。

**注意力机制的局限性**：

- **多头冗余**：某些注意力头学习到相似模式，未充分利用表示容量
- **因果性存疑**：注意力权重展示相关性（correlation），但不一定是因果性（causality）
- **上下文依赖**：同一词在不同上下文中的注意力模式差异巨大

**可信AI的未来方向**：

Arrieta等人[2020]在综述中指出可解释AI的未来趋势：

1. **内在可解释模型**（Inherently Interpretable Models）：设计天然透明的神经网络架构
2. **因果推断**（Causal Inference）：超越相关性，识别特征对预测的因果效应
3. **反事实解释**（Counterfactual Explanations）："如果改变特征X，预测会如何变化？"
4. **对抗鲁棒性**（Adversarial Robustness）：解释应对输入扰动保持稳定

---

## 2.5 本章小结 (Chapter Summary)

本章系统回顾了情感分析领域从传统方法到现代深度学习的技术演进，以及模型可解释性研究的最新进展。**核心结论**总结如下：

### 2.5.1 技术演进的主线 (Main Thread of Technical Evolution)

1. **从特征工程到表示学习**：
   - 传统方法依赖人工特征工程（TF-IDF、N-gram），准确率受限于85-88%
   - 词嵌入（Word2Vec、GloVe）引入分布式语义表示，打破one-hot稀疏瓶颈
   - LSTM/BiLSTM通过循环结构捕捉序列依赖，性能提升至89-91%

2. **从顺序建模到并行建模**：
   - RNN/LSTM的顺序计算限制训练速度和长序列建模能力
   - Transformer的自注意力机制实现并行化，路径长度从O(n)降至O(1)
   - 预训练-微调范式（BERT）在11项NLP任务上达到SOTA，情感分析准确率突破93%

3. **从黑箱模型到可解释模型**：
   - 深度学习模型（LSTM、BERT）被批评为"黑箱"，缺乏决策透明性
   - 注意力机制提供内在可解释性窗口，但存在因果性争议
   - LIME、SHAP等事后解释方法弥补黑箱缺陷，提供局部和全局归因

### 2.5.2 对本研究的启示 (Implications for This Study)

基于文献回顾，本研究的**方法论选择**具有充分理论依据：

1. **模型选择合理性**：
   - **SVM**代表传统机器学习巅峰，作为强基准
   - **BiLSTM**代表深度学习早期范式，验证循环结构在情感分析中的表现
   - **BERT**代表预训练大模型前沿，测试Transformer架构优势

2. **可解释性方法互补**：
   - **注意力分析**（模型特定）：揭示BERT内部的层级特征提取机制
   - **LIME**（局部解释）：识别单个样本预测的关键词汇
   - **SHAP**（全局解释）：量化所有特征的平均贡献，提供统计显著性

3. **研究空白与贡献**：
   - **空白1**：现有BERT可解释性研究多关注单一方法（如仅分析注意力），缺乏多方法交叉验证
   - **空白2**：情感分析领域对BERT注意力的**层级演化机制**（浅→中→深层）缺乏系统性分析
   - **空白3**：BiLSTM在IMDB数据集上表现异常（不如SVM）的深层原因未被充分探讨

### 2.5.3 未解决的问题 (Unresolved Questions)

文献综述揭示以下开放性问题，将在后续章节探索：

| 问题 | 现状 | 本研究探索方向 |
|------|------|----------------|
| **BERT注意力的因果性** | 争议尚存 [Jain & Wallace, 2019] | 通过LIME/SHAP交叉验证注意力（§6.4） |
| **BiLSTM性能瓶颈** | 文献多假设LSTM总优于传统方法 | 实证分析IMDB数据集上BiLSTM失效原因（§5.3） |
| **预训练价值量化** | 缺乏定量分析 | 对比随机初始化vs预训练权重的性能差异（§5.2） |
| **可解释性方法一致性** | Neely等[2021]发现相关性<0.5 | 计算注意力-LIME-SHAP的互相关系数（§6.4） |

### 2.5.4 与本文结构的衔接 (Connection to Thesis Structure)

本章文献综述为后续章节奠定理论基础：

- **→ 第3章**：基于§2.1-§2.3的方法论进展，设计SVM、BiLSTM、BERT三模型对比实验
- **→ 第5章**：验证§2.3.2中BERT性能优势的文献结论，量化提升幅度
- **→ 第6章**：应用§2.4节的注意力、LIME、SHAP方法，深度分析BERT可解释性
- **→ 第7章**：回应§2.5.3的未解决问题，提出原创性贡献

---

**本章参考文献**：

[Baccianella et al., 2010] Stefano Baccianella, Andrea Esuli, and Fabrizio Sebastiani. SentiWordNet 3.0: An Enhanced Lexical Resource for Sentiment Analysis and Opinion Mining. In LREC, volume 10, pages 2200–2204, 2010.

[Bengio et al., 1994] Yoshua Bengio, Patrice Simard, and Paolo Frasconi. Learning Long-term Dependencies with Gradient Descent is Difficult. IEEE Transactions on Neural Networks, 5(2):157–166, 1994.

[Bojanowski et al., 2017] Piotr Bojanowski, Edouard Grave, Armand Joulin, and Tomas Mikolov. Enriching Word Vectors with Subword Information. Transactions of the Association for Computational Linguistics, 5:135–146, 2017.

[Breiman, 2001] Leo Breiman. Random Forests. Machine Learning, 45(1):5–32, 2001.

[Fan et al., 2008] Rong-En Fan, Kai-Wei Chang, Cho-Jui Hsieh, Xiang-Rui Wang, and Chih-Jen Lin. LIBLINEAR: A Library for Large Linear Classification. Journal of Machine Learning Research, 9:1871–1874, 2008.

[Hu & Liu, 2004] Minqing Hu and Bing Liu. Mining and Summarizing Customer Reviews. In KDD, pages 168–177, 2004.

[Hutto & Gilbert, 2014] Clayton Hutto and Eric Gilbert. VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. In ICWSM, volume 8, pages 216–225, 2014.

[Jain & Wallace, 2019] Sarthak Jain and Byron C Wallace. Attention is not Explanation. In NAACL-HLT, pages 3543–3556, 2019.

[Lan et al., 2020] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. arXiv preprint arXiv:1909.11942, 2020.

[Liu et al., 2019] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv preprint arXiv:1907.11692, 2019.

[Loshchilov & Hutter, 2019] Ilya Loshchilov and Frank Hutter. Decoupled Weight Decay Regularization. In ICLR, 2019.

[Lundberg & Lee, 2017] Scott M Lundberg and Su-In Lee. A Unified Approach to Interpreting Model Predictions. In NeurIPS, volume 30, pages 4765–4774, 2017.

[Maas et al., 2011] Andrew L Maas, Raymond E Daly, Peter T Pham, Dan Huang, Andrew Y Ng, and Christopher Potts. Learning Word Vectors for Sentiment Analysis. In ACL-HLT, pages 142–150, 2011.

[Mikolov et al., 2013] Tomas Mikolov, Kai Chen, Greg S Corrado, and Jeffrey Dean. Efficient Estimation of Word Representations in Vector Space. arXiv preprint arXiv:1301.3781, 2013.

[Pang & Lee, 2004] Bo Pang and Lillian Lee. A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts. In ACL, pages 271–278, 2004.

[Pang & Lee, 2008] Bo Pang and Lillian Lee. Opinion Mining and Sentiment Analysis. Foundations and Trends in Information Retrieval, 2(1–2):1–135, 2008.

[Pang et al., 2002] Bo Pang, Lillian Lee, and Shivakumar Vaithyanathan. Thumbs up? Sentiment Classification Using Machine Learning Techniques. In EMNLP, pages 79–86, 2002.

[Pennington et al., 2014] Jeffrey Pennington, Richard Socher, and Christopher D Manning. GloVe: Global Vectors for Word Representation. In EMNLP, pages 1532–1543, 2014.

[Salton & Buckley, 1988] Gerard Salton and Christopher Buckley. Term-weighting Approaches in Automatic Text Retrieval. Information Processing & Management, 24(5):513–523, 1988.

[Sanh et al., 2019] Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter. arXiv preprint arXiv:1910.01108, 2019.

[Schuster & Paliwal, 1997] Mike Schuster and Kuldip K Paliwal. Bidirectional Recurrent Neural Networks. IEEE Transactions on Signal Processing, 45(11):2673–2681, 1997.

[Shapley, 1953] Lloyd S Shapley. A Value for N-person Games. Contributions to the Theory of Games, 2(28):307–317, 1953.

[Slack et al., 2020] Dylan Slack, Sophie Hilgard, Emily Jia, Sameer Singh, and Himabindu Lakkaraju. Fooling LIME and SHAP: Adversarial Attacks on Post Hoc Explanation Methods. In AAAI/ACM AIES, pages 180–186, 2020.

[Socher et al., 2013] Richard Socher, Alex Perelygin, Jean Wu, Jason Chuang, Christopher D Manning, Andrew Y Ng, and Christopher Potts. Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. In EMNLP, pages 1631–1642, 2013.

[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is All You Need. In NeurIPS, pages 5998–6008, 2017.