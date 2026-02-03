# TCC图表索引 (Figures Index)

本文档提供TCC论文所有章节图表的详细索引和使用说明。

---

## 📊 图表概览

**第5章**: 8张图表（实验结果对比）  
**第6章**: 10张图表 + 3个HTML可视化（可解释性分析）  
**总计**: 18张图表 + 3个HTML  
**格式**: PDF (矢量图，打印) + PNG (位图，电子版)  
**分辨率**: 300 DPI (论文标准)  
**总大小**: 约12.0MB

---

## 🔬 第5章图表列表 (实验结果)

### **5.2节 - SVM模型** (3张图)

#### **图5.1: SVM混淆矩阵**
- **文件**: `chapter5/svm/fig5-1_svm_confusion_matrix.{pdf,png}`
- **内容**: SVM模型在测试集上的混淆矩阵热力图
- **性能**: 准确率87.64%, TN=1102, FP=148, FN=161, TP=1089
- **用途**: 展示SVM的分类性能和错误分布
- **大小**: PDF 22KB, PNG 98KB

#### **图5.2: SVM的ROC曲线**
- **文件**: `chapter5/svm/fig5-2_svm_roc_curve.{pdf,png}`
- **内容**: SVM的ROC曲线，AUC=0.9472
- **用途**: 展示SVM的排序质量和阈值鲁棒性
- **大小**: PDF 23KB, PNG 135KB

#### **图5.3: SVM特征重要性**
- **文件**: `chapter5/svm/fig5-3_svm_feature_importance.{pdf,png}`
- **内容**: Top 15正面和负面特征词汇的权重条形图
- **关键发现**: "excellent" +3.28, "worst" -4.34
- **用途**: 展示SVM的可解释性
- **大小**: PDF 23KB, PNG 182KB

### **5.3节 - BiLSTM模型** (3张图)

#### **图5.5: BiLSTM训练曲线**
- **文件**: `chapter5/lstm/fig5-5_lstm_training_curves.{pdf,png}`
- **内容**: 训练和验证的损失曲线、准确率曲线
- **关键发现**: 过拟合现象（训练97%，验证86%）
- **用途**: 分析训练过程和过拟合问题
- **大小**: PDF 16KB, PNG 225KB

#### **图5.6: BiLSTM混淆矩阵**
- **文件**: `chapter5/lstm/fig5-6_lstm_confusion_matrix.{pdf,png}`
- **内容**: BiLSTM在测试集上的混淆矩阵
- **性能**: 准确率85.48%, TN=1040, FP=210, FN=153, TP=1097
- **用途**: 对比SVM，发现BiLSTM假正例偏多
- **大小**: PDF 18KB, PNG 88KB

#### **图5.7: BiLSTM的ROC曲线**
- **文件**: `chapter5/lstm/fig5-7_lstm_roc_curve.{pdf,png}`
- **内容**: BiLSTM的ROC曲线，AUC=0.9351
- **用途**: 展示BiLSTM的排序性能
- **大小**: PDF 19KB, PNG 129KB

### **5.5节 - 模型综合对比** (2张图)

#### **图5.8: 模型性能对比雷达图**
- **文件**: `chapter5/comparison/fig5-8_model_comparison_metrics.{pdf,png}`
- **内容**: SVM、BiLSTM、BERT在5个性能指标上的雷达图+条形图
- **指标**: Accuracy, Precision, Recall, F1, ROC-AUC
- **关键发现**: BERT全面领先，SVM次之，BiLSTM垫底
- **用途**: 直观对比三个模型的综合性能
- **大小**: PDF 29KB, PNG 347KB

#### **图5.9: 三模型混淆矩阵对比**
- **文件**: `chapter5/comparison/fig5-9_model_comparison_confusion_matrices.{pdf,png}`
- **内容**: SVM、BiLSTM、BERT的混淆矩阵并排对比
- **关键发现**: BERT错误最少（174个），BiLSTM最多（363个）
- **用途**: 直观对比三个模型的错误分布
- **大小**: PDF 28KB, PNG 171KB

---

## 🎨 第6章图表列表

### **6.1节 - 注意力机制可视化** (8张图)

#### **图6.1: 跨层注意力演化**
- **文件**: `chapter6/attention/fig6-1_attention_across_layers.{pdf,png}`
- **内容**: BERT 12层的平均注意力权重变化曲线
- **用途**: 展示层级化注意力演变模式（早期分散→后期集中）
- **关键发现**: 后期层(9-12)注意力集中度显著高于早期层
- **大小**: PDF 58KB, PNG 155KB

#### **图6.2: 各层注意力对比**
- **文件**: `chapter6/attention/fig6-2_layer_comparison.{pdf,png}`
- **内容**: 第1层、第6层、第12层的注意力热力图并排对比
- **用途**: 直观展示不同层的注意力模式差异
- **关键发现**: 从全局分散到局部集中的清晰演变
- **大小**: PDF 102KB, PNG 152KB

#### **图6.3: 注意力头重要性分析**
- **文件**: `chapter6/attention/fig6-3_head_importance_analysis.{pdf,png}`
- **内容**: 第12层12个注意力头的多样性指标(标准差)
- **用途**: 展示注意力头的功能专业化
- **关键发现**: Head 8最分散(std=0.209), Head 11最集中(std=0.020)
- **大小**: PDF 45KB, PNG 143KB

#### **图6.4: 正负情感注意力模式对比**
- **文件**: `chapter6/attention/fig6-4_positive_vs_negative_attention.{pdf,png}`
- **内容**: 正面和负面评论的注意力热力图并排对比
- **用途**: 展示正负样本的注意力分布差异
- **关键发现**: 负面评论注意力更集中，正面评论更分散
- **大小**: PDF 88KB, PNG 177KB

#### **图6.5: 正面评论注意力热力图**
- **文件**: `chapter6/attention/fig6-5_attention_heatmap_positive.{pdf,png}`
- **内容**: 单个正面评论的详细注意力热力图
- **样本文本**: "This movie is absolutely fantastic! I loved every moment..."
- **用途**: 具体案例展示
- **大小**: PDF 65KB, PNG 129KB

#### **图6.6: 最高注意力词汇分布**
- **文件**: `chapter6/attention/fig6-6_top_attended_tokens.{pdf,png}`
- **内容**: Top 20高注意力词汇的条形图/词云图
- **用途**: 汇总分析50个样本的注意力模式
- **关键发现**: 强情感词汇（尤其负面词）获得最高注意力
- **大小**: PDF 38KB, PNG 82KB

#### **图6.7: 所有注意力头可视化（补充）**
- **文件**: `chapter6/attention/fig6-7_all_heads_sample_0.{pdf,png}`
- **内容**: 单个样本在所有12个头上的注意力热力图网格
- **用途**: 详细展示多头注意力的并行多样性
- **可选**: 可作为附录或在线补充材料
- **大小**: PDF 215KB, PNG 431KB

#### **图6.8: 最后层注意力热力图（补充）**
- **文件**: `chapter6/attention/fig6-8_heatmap_sample_0_last_layer.{pdf,png}`
- **内容**: 单个样本在第12层的高分辨率注意力热力图
- **用途**: 展示最任务相关层的细节
- **可选**: 可作为放大图或详细案例
- **大小**: PDF 98KB, PNG 195KB

---

### **6.2节 - LIME局部可解释性** (1张图 + 3个HTML)

#### **图6.9: LIME特征重要性聚合**
- **文件**: `chapter6/lime/fig6-9_lime_top_features.{pdf,png}`
- **内容**: 20个样本的LIME分析聚合，Top 20特征的权重条形图
- **用途**: 展示对预测影响最大的词汇（正面vs负面）
- **关键发现**: "worse"权重-0.546，"most"权重+0.224
- **大小**: PDF 24KB, PNG 149KB

#### **HTML可视化1: 正面评论解释**
- **文件**: `chapter6/lime/lime_positive_example.html`
- **内容**: LIME生成的交互式HTML，彩色高亮正面评论中的重要词汇
- **样本**: 典型正面评论（模型预测Positive 99.8%）
- **用途**: 展示LIME的人类友好界面
- **使用**: 在浏览器中打开查看，或截图插入论文
- **大小**: 1.2MB

#### **HTML可视化2: 负面评论解释**
- **文件**: `chapter6/lime/lime_negative_example.html`
- **内容**: LIME生成的负面评论解释
- **样本**: 典型负面评论（模型预测Negative 99.7%）
- **用途**: 与正面案例对比
- **大小**: 1.2MB

#### **HTML可视化3: 误分类案例解释**
- **文件**: `chapter6/lime/lime_misclassified_example.html`
- **内容**: LIME对误分类样本的解释
- **样本**: 真实Positive，预测Negative（错误）
- **用途**: 分析模型弱点，识别决策偏差
- **关键发现**: "predictable"过度权重导致误判
- **大小**: 1.2MB

**HTML截图建议**:
- 使用浏览器打开HTML文件
- 截取关键部分（高亮词汇和权重条形图）
- 保存为高分辨率PNG（建议1200px宽度）
- 可使用Python+Selenium自动化截图（见scripts/generate_screenshots.py）

---

### **6.3节 - SHAP全局可解释性** (1张图)

#### **图6.10: SHAP词级重要性示例**
- **文件**: `chapter6/shap/fig6-10_word_importance_example.{pdf,png}`
- **内容**: 单个样本的SHAP值可视化，条形图展示每个词的边际贡献
- **样本**: 正面评论（基线概率0.9978）
- **用途**: 展示SHAP的词级归因
- **关键发现**: "fantastic!"贡献+0.0005，权重量级小于LIME
- **大小**: PDF 23KB, PNG 104KB

---

## 📏 图表使用指南

### **在Markdown中引用图表**

```markdown
![图6.1 跨层注意力演化](../figures/chapter6/attention/fig6-1_attention_across_layers.png)

*图6.1：BERT各层的平均注意力权重变化。横轴表示层数（1-12），纵轴表示平均注意力值。*
```

### **在LaTeX中引用图表**

```latex
\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.8\textwidth]{figures/chapter6/attention/fig6-1_attention_across_layers.pdf}
    \caption{跨层注意力演化。BERT各层的平均注意力权重变化。}
    \label{fig:attention_across_layers}
\end{figure}

如图\ref{fig:attention_across_layers}所示...
```

### **格式选择建议**

- **打印版论文**: 使用PDF（矢量图，缩放无损）
- **电子版/在线**: 使用PNG（兼容性好，文件小）
- **演示/答辩**: 使用PNG（PowerPoint/Beamer更好支持）

---

## 📊 图表数据源

所有图表基于以下实验数据生成：

- **模型**: BERT-base-uncased, 93.04%测试准确率
- **测试集**: IMDB 2,500样本
- **分析样本**: 
  - 注意力: 50个样本（正负各25）
  - LIME: 20个样本（18正确，2误分类）
  - SHAP: 10个样本（计算限制）
- **随机种子**: 42（保证可重现性）

---

## 🔧 图表生成脚本

所有图表由以下Jupyter Notebooks生成：

- **注意力图表**: `notebooks/10_attention_visualization.ipynb`
- **LIME图表**: `notebooks/11_lime_explanations.ipynb`
- **SHAP图表**: `notebooks/12_shap_analysis.ipynb`

重新生成图表：
```bash
jupyter nbconvert --execute --to notebook \
    notebooks/10_attention_visualization.ipynb \
    notebooks/11_lime_explanations.ipynb \
    notebooks/12_shap_analysis.ipynb
```

---

## 📝 图表质量检查清单

在提交论文前，请确认：

- [ ] 所有图表的PDF和PNG版本均已生成
- [ ] 图表分辨率达到300 DPI
- [ ] 图表标题和轴标签清晰可读
- [ ] 图表颜色在黑白打印时仍可区分
- [ ] 图表尺寸适合论文版面（建议宽度12-18cm）
- [ ] 所有图表在正文中被引用
- [ ] 图注(caption)完整且准确
- [ ] HTML截图（如需要）已生成并保存

---

## 🎨 图表设计规范

本项目遵循以下可视化最佳实践：

- **字体**: 
  - 标题: 14pt, 粗体
  - 轴标签: 12pt
  - 刻度: 10pt
- **颜色方案**: 
  - 正面: 蓝色/绿色系（#2E7D32, #1976D2）
  - 负面: 红色/橙色系（#D32F2F, #F57C00）
  - 中性: 灰色系（#757575）
- **图表尺寸**: 
  - 单栏: 8cm宽
  - 双栏: 16cm宽
  - 高度: 6-10cm
- **线条**: 
  - 主线: 2pt
  - 辅助线/网格: 0.5pt, 灰色

---

## 📞 技术支持

如需重新生成或修改图表，请参考：

- **AGENTS.md**: AI开发指南
- **notebooks/**: 完整的生成代码
- **results/interpretability/**: 原始输出文件

---

**最后更新**: 2026-02-02  
**维护者**: 秦嘉鹏  
**版本**: 1.0
