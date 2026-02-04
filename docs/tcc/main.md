# IMDB影评情感分类的深度学习模型可解释性分析

**Interpretability Analysis of Deep Learning Models for IMDB Sentiment Classification**

---

## 论文信息 (Thesis Information)

**作者 (Author)**: 秦嘉鹏 (Qin Jiapeng)  
**学位 (Degree)**: 硕士学位论文 (Master's Thesis)  
**学校 (Institution)**: 里约热内卢联邦大学 (Universidade Federal do Rio de Janeiro, UFRJ)  
**院系 (Department)**: 人工智能MBA (MBA in Artificial Intelligence)  
**指导老师 (Advisor)**: Professor Vitor Batista  
**日期 (Date)**: 2026年2月

---

## 摘要 (Abstract - 中文)

本研究针对IMDB影评数据集，系统地探索了深度学习模型（特别是BERT）在情感分类任务中的可解释性。通过结合注意力机制可视化、LIME（局部可解释模型不可知解释）和SHAP（Shapley加性解释）三种互补的可解释性方法，深入分析了BERT模型的决策过程和特征重要性模式。

实验结果表明，BERT在IMDB测试集上达到了93.04%的准确率。可解释性分析揭示了模型的层级化注意力演变、注意力头的功能专业化，以及模型对强情感词汇的显著依赖。研究发现模型在处理包含矛盾情感信号和转折结构的评论时存在脆弱性，为模型改进指明了方向。

本研究的贡献在于提供了一个多维度的可解释性分析框架，不仅有助于理解BERT在情感分类中的工作机制，也为深度学习模型的可信度和实际应用提供了重要参考。

**关键词**: 情感分析，深度学习，可解释性，BERT，注意力机制，LIME，SHAP

---

## Abstract (English)

This research systematically explores the interpretability of deep learning models, particularly BERT, in sentiment classification tasks using the IMDB movie review dataset. By combining three complementary interpretability methods—attention mechanism visualization, LIME (Local Interpretable Model-agnostic Explanations), and SHAP (SHapley Additive exPlanations)—we conduct an in-depth analysis of BERT's decision-making process and feature importance patterns.

Experimental results show that BERT achieves 93.04% accuracy on the IMDB test set. The interpretability analysis reveals hierarchical attention evolution, functional specialization of attention heads, and the model's significant dependence on strong sentiment-bearing words. The study identifies model vulnerabilities in handling reviews with contradictory sentiment signals and contrastive structures, pointing toward directions for model improvement.

The contribution of this research lies in providing a multi-dimensional interpretability analysis framework that not only helps understand BERT's working mechanism in sentiment classification but also provides important references for the trustworthiness and practical application of deep learning models.

**Keywords**: Sentiment Analysis, Deep Learning, Interpretability, BERT, Attention Mechanism, LIME, SHAP

---

## 目录 (Table of Contents)

1. [第1章 引言 (Introduction)](chapters/chapter1_Introduction.md)
   - 1.1 研究背景与动机
   - 1.2 问题陈述
   - 1.3 研究目标与贡献
   - 1.4 论文组织结构
   - 1.5 本章小结

2. [第2章 文献综述 (Literature Review)](chapters/chapter2_Literature_Review.md)
   - 2.1 情感分析方法演进
   - 2.2 深度学习在NLP中的应用
   - 2.3 预训练模型革命
   - 2.4 模型可解释性研究
   - 2.5 本章小结

3. [第3章 数据集与方法论 (Dataset and Methodology)](chapters/chapter3_Dataset_and_Methodology.md)
   - 3.1 IMDB数据集
   - 3.2 传统机器学习方法：支持向量机
   - 3.3 深度学习方法：双向长短期记忆网络
   - 3.4 预训练语言模型：BERT
   - 3.5 评估指标体系
   - 3.6 本章小结

4. [第4章 模型实现 (Model Implementation)](chapters/chapter4_Model_Implementation.md)
   - 4.1 实验环境配置
   - 4.2 数据预处理流程
   - 4.3 SVM实现细节
   - 4.4 BiLSTM实现细节
   - 4.5 BERT实现细节
   - 4.6 可解释性工具集成
   - 4.7 本章小结

5. [第5章 实验结果 (Experimental Results)](chapters/chapter5_Experimental_Results.md)
   - 5.1 实验设置
   - 5.2 传统机器学习基线
   - 5.3 深度学习基线
   - 5.4 BERT模型表现
   - 5.5 模型综合对比分析
   - 5.6 本章小结

6. **[第6章 模型可解释性分析 (Model Interpretability Analysis)](chapters/chapter6_interpretability.md)** **（核心章节）**
   - 6.1 注意力机制可视化
   - 6.2 LIME局部可解释性分析
   - 6.3 SHAP全局可解释性分析
   - 6.4 综合讨论与发现

7. [第7章 结论与展望 (Conclusion and Future Work)](chapters/chapter7_Conclusion_and_Future_Work.md)
   - 7.1 研究总结
   - 7.2 主要贡献
   - 7.3 局限性讨论
   - 7.4 未来研究方向
   - 7.5 结语

---

## 图表目录 (List of Figures)

详见各章节内容。主要图表包括：

**第6章图表** (Chapter 6 Figures):
- 图6.1: 跨层注意力演化
- 图6.2: 各层注意力对比
- 图6.3: 注意力头重要性分析
- 图6.4: 正负情感注意力模式对比
- 图6.5: 正面评论注意力热力图
- 图6.6: 最高注意力词汇分布
- 图6.9: LIME特征重要性聚合
- 图6.10: SHAP词级重要性示例

---

## 表格目录 (List of Tables)

详见各章节内容。主要表格包括：

**第6章表格** (Chapter 6 Tables):
- 表6.2: LIME发现的Top正负面词汇
- 表6.3: SHAP全局Top特征
- 表6.4: 三种可解释性方法的系统对比

---

## 参考文献 (References)

参考文献采用BibTeX格式管理，详见 [references.bib](references.bib)

主要参考文献包括：
- Devlin et al. (2019) - BERT: Pre-training of Deep Bidirectional Transformers
- Ribeiro et al. (2016) - "Why Should I Trust You?" (LIME)
- Lundberg & Lee (2017) - A Unified Approach to Interpreting Model Predictions (SHAP)
- Vaswani et al. (2017) - Attention is All You Need
- Clark et al. (2019) - What Does BERT Look At?
- Maas et al. (2011) - Learning Word Vectors for Sentiment Analysis (IMDB Dataset)

完整参考文献列表请参见 references.bib 文件（包含30+篇学术论文）。

---

## 附录 (Appendices)

### 附录A: 实验配置详情
- 硬件配置：NVIDIA GeForce RTX 5070 Ti (16GB)
- 软件环境：Python 3.14, PyTorch 2.10.0, CUDA 13.0
- 随机种子：42（保证可重现性）

### 附录B: 代码仓库
- GitHub: [ufrj-sentiment-analysis](https://github.com/qjp88995/ufrj-sentiment-analysis)
- 包含完整的实验代码、数据处理脚本和可视化工具

### 附录C: 数据统计
- 训练集：20,000样本
- 验证集：2,500样本
- 测试集：2,500样本
- 类别平衡：50% 正面，50% 负面

---

## 致谢 (Acknowledgments)

感谢我的导师 Professor Vitor Batista 在研究过程中的悉心指导和支持。感谢里约热内卢联邦大学人工智能MBA项目提供的学术资源和研究环境。感谢家人和朋友在攻读硕士学位期间的理解和鼓励。

Special thanks to my advisor Professor Vitor Batista for his guidance and support throughout this research. Thanks to the MBA in Artificial Intelligence program at UFRJ for providing academic resources and research environment. Thanks to my family and friends for their understanding and encouragement during my master's studies.

---

## 版权声明 (Copyright)

本论文版权归作者所有。遵循UFRJ学术规范和MIT开源协议。

---

**文档版本**: 1.0  
**最后更新**: 2026-02-03  
**状态**: 已完成 (Completed)

---

## 使用说明 (Usage Notes)

### 如何编译此文档

本论文使用Markdown格式撰写，可通过以下方式转换为最终格式：

1. **转换为PDF** (使用Pandoc):
```bash
pandoc main.md -o thesis.pdf --pdf-engine=xelatex \
  --bibliography=references.bib --csl=abnt.csl \
  -V documentclass=book -V geometry:margin=2.5cm
```

2. **转换为LaTeX**:
```bash
pandoc main.md -o thesis.tex --bibliography=references.bib
```

3. **转换为Word**:
```bash
pandoc main.md -o thesis.docx --bibliography=references.bib
```

### 图表引用格式

所有图表使用相对路径引用：
```markdown
![图6.1 跨层注意力演化](figures/chapter6/attention/fig6-1_attention_across_layers.png)
```

### 参考文献引用

使用标准的学术引用格式：
```markdown
BERT模型 [Devlin et al., 2019] 通过...
```

---

**注**: 本文档遵循ABNT（巴西技术标准协会）学术论文格式规范。
