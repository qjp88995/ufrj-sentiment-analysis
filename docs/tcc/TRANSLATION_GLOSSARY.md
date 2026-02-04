# Translation Glossary - 翻译术语表

**Project**: IMDB Sentiment Analysis Thesis English Translation  
**Created**: 2026-02-04  
**Purpose**: Ensure terminology consistency across all 7 chapters

---

## Usage Guidelines 使用规范

### 1. Abbreviation Rules 缩写规则
- **First occurrence**: Full term + abbreviation in parentheses
  - Example: "sentiment analysis (SA)"
- **Subsequent occurrences**: Use abbreviation or full term based on context
  - Use abbreviation when the term appears frequently in the same section
  - Use full term when readability is more important

### 2. Model Names 模型名称
- **Always uppercase**: BERT, LSTM, SVM, RNN, CNN
- **Proper capitalization**: Transformer, Word2Vec, GloVe, BERT-base, BERT-large

### 3. Dataset Names 数据集名称
- **Full name first**: IMDB Movie Reviews Dataset
- **Subsequent**: IMDB dataset or IMDB

### 4. Citation Format 引用格式
- **Keep as-is**: [Author, Year] format unchanged
- Example: [Devlin et al., 2019]

---

## A. Core Concepts 核心概念 (15 terms)

| Chinese 中文 | English (First Occurrence) 首次出现 | Subsequent 后续 | Notes 备注 |
|------------|-----------------------------------|----------------|-----------|
| 情感分析 | sentiment analysis (SA) | SA or sentiment analysis | NOT "emotion analysis" |
| 可解释性 | interpretability | interpretability | Distinct from explainability |
| 可说明性 | explainability | explainability | Used for post-hoc methods |
| 注意力机制 | attention mechanism | attention mechanism | - |
| 自注意力 | self-attention | self-attention | Hyphenated |
| 多头注意力 | multi-head attention | multi-head attention | Hyphenated |
| 预训练语言模型 | pre-trained language model (PLM) | PLM | Hyphenated "pre-trained" |
| 微调 | fine-tuning | fine-tuning | Hyphenated |
| 迁移学习 | transfer learning | transfer learning | - |
| 黑盒模型 | black-box model | black-box model | Hyphenated |
| 可信人工智能 | trustworthy AI | trustworthy AI | - |
| 用户生成内容 | user-generated content (UGC) | UGC | Hyphenated |
| 意见挖掘 | opinion mining | opinion mining | Synonym of SA |
| 范式转变 | paradigm shift | paradigm shift | - |
| 最新技术 | state-of-the-art (SOTA) | SOTA | Hyphenated when adjective |

---

## B. Models and Methods 模型与方法 (18 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 支持向量机 | Support Vector Machine (SVM) | Always uppercase SVM |
| 长短期记忆网络 | Long Short-Term Memory (LSTM) | Always uppercase LSTM |
| 双向LSTM | Bidirectional LSTM (BiLSTM) | Always uppercase BiLSTM |
| BERT | BERT | Do NOT expand in body text |
| Transformer | Transformer | Capital T |
| 循环神经网络 | Recurrent Neural Network (RNN) | Always uppercase RNN |
| 门控循环单元 | Gated Recurrent Unit (GRU) | Always uppercase GRU |
| 卷积神经网络 | Convolutional Neural Network (CNN) | Always uppercase CNN |
| 词嵌入 | word embeddings | Plural form |
| 分布式表示 | distributed representations | - |
| TF-IDF | TF-IDF | Hyphenated, all caps |
| 朴素贝叶斯 | Naive Bayes | Capital N, B |
| 逻辑回归 | logistic regression | Lowercase |
| 随机森林 | Random Forest | Capital R, F |
| Word2Vec | Word2Vec | CamelCase |
| GloVe | GloVe | Mixed case |
| FastText | FastText | CamelCase |
| 最大熵 | Maximum Entropy | Capital M, E |

---

## C. Interpretability Methods 可解释性方法 (12 terms)

| Chinese 中文 | English (First Occurrence) | Subsequent | Notes 备注 |
|------------|---------------------------|-----------|-----------|
| LIME | Local Interpretable Model-agnostic Explanations (LIME) | LIME | Expand on first use |
| SHAP | SHapley Additive exPlanations (SHAP) | SHAP | Note capital H in SHapley |
| Shapley值 | Shapley value | Shapley value | Named after Lloyd Shapley |
| 注意力权重 | attention weights | attention weights | Plural |
| 注意力头 | attention head | attention head | Singular |
| 注意力模式 | attention pattern | attention pattern | - |
| 特征重要性 | feature importance | feature importance | - |
| 特征归因 | feature attribution | feature attribution | - |
| 局部近似 | local approximation | local approximation | - |
| 注意力可视化 | attention visualization | attention visualization | - |
| 探针任务 | probing tasks | probing tasks | Plural |
| 对抗样本 | adversarial examples | adversarial examples | - |

---

## D. Evaluation Metrics 评估指标 (15 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 准确率 | accuracy | - |
| 精确率 | precision | - |
| 召回率 | recall | - |
| F1分数 | F1-score | Hyphenated |
| ROC曲线 | Receiver Operating Characteristic (ROC) curve | Expand ROC first |
| AUC | Area Under the Curve (AUC) | Expand first |
| ROC-AUC | ROC-AUC | Combined metric |
| 混淆矩阵 | confusion matrix | - |
| 统计显著性 | statistical significance | - |
| McNemar检验 | McNemar's test | Apostrophe |
| 卡方检验 | chi-square test | Hyphenated |
| 真阳性率 | True Positive Rate (TPR) | Capital words |
| 假阳性率 | False Positive Rate (FPR) | Capital words |
| 真阴性 | True Negative (TN) | - |
| 假阴性 | False Negative (FN) | - |

---

## E. Data and Datasets 数据相关 (12 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| IMDB数据集 | IMDB Movie Reviews Dataset | Full name first |
| 训练集 | training set | - |
| 验证集 | validation set | - |
| 测试集 | test set | - |
| 类别平衡 | class balance | - |
| 数据增强 | data augmentation | - |
| 分层采样 | stratified sampling | - |
| 交叉验证 | cross-validation | Hyphenated |
| K折交叉验证 | K-fold cross-validation | K-fold with hyphen |
| 情感极性 | sentiment polarity | - |
| 标注 | annotation / labeling | Context-dependent |
| 样本 | sample / instance | Context-dependent |

---

## F. Training and Optimization 训练与优化 (12 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 超参数 | hyperparameter | One word |
| 学习率 | learning rate | - |
| 批次大小 | batch size | - |
| 训练轮次 | epoch | Singular form |
| 优化器 | optimizer | - |
| AdamW | AdamW | Capital A, W |
| 梯度下降 | gradient descent | - |
| 反向传播 | backpropagation | One word |
| 梯度裁剪 | gradient clipping | - |
| 权重衰减 | weight decay | - |
| Dropout | dropout | Lowercase when used as technique |
| 早停 | early stopping | - |

---

## G. Architecture Components 架构组件 (10 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 编码器 | encoder | - |
| 解码器 | decoder | - |
| 嵌入层 | embedding layer | - |
| 隐藏层 | hidden layer | - |
| 全连接层 | fully connected layer | - |
| 激活函数 | activation function | - |
| Softmax | softmax | Lowercase |
| ReLU | ReLU | Mixed case |
| 门控机制 | gating mechanism | - |
| 残差连接 | residual connection | - |

---

## H. NLP-Specific Terms NLP专用术语 (12 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 自然语言处理 | Natural Language Processing (NLP) | Expand first |
| 词汇表 | vocabulary | - |
| 词元 | token | - |
| 分词 | tokenization | - |
| 位置编码 | positional encoding | - |
| 遮蔽语言模型 | Masked Language Model (MLM) | Capital letters |
| 下一句预测 | Next Sentence Prediction (NSP) | Capital letters |
| 序列长度 | sequence length | - |
| 填充 | padding | - |
| 截断 | truncation | - |
| 上下文窗口 | context window | - |
| 语言模型 | language model | - |

---

## I. Error and Analysis Terms 错误与分析 (10 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 错误率 | error rate | - |
| 误分类 | misclassification | One word |
| 错误案例 | error case / failed case | - |
| 转折结构 | contrastive structure | - |
| 讽刺识别 | sarcasm detection | - |
| 长距离依赖 | long-range dependency | Hyphenated |
| 标注歧义 | annotation ambiguity | - |
| 错误模式 | error pattern | - |
| 案例研究 | case study | - |
| 定性分析 | qualitative analysis | - |

---

## J. Academic Writing 学术写作 (8 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 研究问题 | research question (RQ) | Use RQ1, RQ2... |
| 研究目标 | research objective | - |
| 研究贡献 | research contribution | - |
| 理论贡献 | theoretical contribution | - |
| 实证贡献 | empirical contribution | - |
| 工程贡献 | engineering contribution | - |
| 局限性 | limitation | - |
| 未来工作 | future work | - |

---

## K. Statistical Terms 统计术语 (8 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 相关系数 | correlation coefficient | - |
| Pearson相关 | Pearson correlation | Capital P |
| p值 | p-value | Lowercase p, hyphenated |
| 显著性水平 | significance level | - |
| 置信区间 | confidence interval | - |
| 标准差 | standard deviation | - |
| 均值 | mean | - |
| 方差 | variance | - |

---

## L. Application Domains 应用领域 (8 terms)

| Chinese 中文 | English | Notes 备注 |
|------------|---------|-----------|
| 商业智能 | business intelligence | - |
| 金融市场 | financial market | - |
| 政治舆情 | political opinion monitoring | - |
| 智能客服 | intelligent customer service | - |
| 内容审核 | content moderation | - |
| 舆情监测 | opinion monitoring | - |
| 市场预测 | market prediction | - |
| 客户满意度 | customer satisfaction | - |

---

## Translation Quality Checklist 翻译质量检查清单

### Before Starting Each Chapter 每章开始前
- [ ] Review relevant terms in this glossary
- [ ] Note domain-specific terms for the chapter
- [ ] Prepare reference materials (similar English papers)

### During Translation 翻译过程中
- [ ] Mark uncertain translations with `[?]`
- [ ] Keep track of new terms not in glossary
- [ ] Maintain consistency with previous chapters

### After Completing Each Chapter 每章完成后
- [ ] Verify all key terms against glossary
- [ ] Check first occurrence of abbreviations are expanded
- [ ] Ensure model names are correctly capitalized
- [ ] Verify numbers and percentages are accurate
- [ ] Check LaTeX formulas are unchanged
- [ ] Validate table formatting
- [ ] Test figure reference links
- [ ] Confirm citation format consistency

---

## Version History 版本历史

- **v1.0** (2026-02-04): Initial glossary with 130+ terms
- Future updates will be tracked here

---

**Total Terms**: 130+  
**Last Updated**: 2026-02-04  
**Maintained By**: Translation Project Team
