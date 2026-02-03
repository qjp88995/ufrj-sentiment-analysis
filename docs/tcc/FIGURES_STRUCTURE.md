# TCC图表结构与命名规范 (Figures Structure and Naming Convention)

> **文档版本**: 1.0  
> **最后更新**: 2026-02-02  
> **维护者**: 秦嘉鹏  
> **适用范围**: IMDB情感分析TCC论文所有章节

---

## 📋 目录

- [1. 概述](#1-概述)
- [2. 目录结构规范](#2-目录结构规范)
- [3. 文件命名规范](#3-文件命名规范)
- [4. Markdown引用规范](#4-markdown引用规范)
- [5. 图表质量标准](#5-图表质量标准)
- [6. 各章节图表清单](#6-各章节图表清单)
- [7. 维护指南](#7-维护指南)

---

## 1. 概述

### 1.1 设计原则

本TCC论文的图表管理遵循以下核心原则：

1. **统一性 (Uniformity)**: 所有章节采用相同的目录结构和命名规范
2. **可追溯性 (Traceability)**: 文件名清晰反映图表编号和内容
3. **双格式 (Dual Format)**: 同时提供PDF（打印）和PNG（电子版）
4. **高质量 (High Quality)**: 统一300 DPI分辨率，满足论文出版标准
5. **模块化 (Modularity)**: 按章节分目录，便于独立管理和更新

### 1.2 适用章节

| 章节 | 图表数量 | 状态 |
|-----|---------|------|
| 第1章 引言 | 0-2张 | 待规划 |
| 第2章 相关工作 | 0-3张 | 待规划 |
| 第3章 方法论 | 3-5张 | 待规划 |
| 第4章 实现 | 2-4张 | 待规划 |
| **第5章 实验结果** | **8张** | ✅ 已完成 |
| **第6章 可解释性分析** | **10张 + 3个HTML** | ✅ 已完成 |
| 第7章 结论 | 0-1张 | 待规划 |

---

## 2. 目录结构规范

### 2.1 根目录结构

```
docs/tcc/figures/
├── README.md                    # 总索引文档（详细图表列表）
├── chapter1/                    # 第1章图表（如有）
├── chapter2/                    # 第2章图表（如有）
├── chapter3/                    # 第3章图表（如有）
├── chapter4/                    # 第4章图表（如有）
├── chapter5/                    # 第5章图表 ✅
│   ├── svm/                     # 子分类：SVM模型
│   ├── lstm/                    # 子分类：BiLSTM模型
│   └── comparison/              # 子分类：模型对比
├── chapter6/                    # 第6章图表 ✅
│   ├── attention/               # 子分类：注意力分析
│   ├── lime/                    # 子分类：LIME解释
│   └── shap/                    # 子分类：SHAP分析
└── chapter7/                    # 第7章图表（如有）
```

### 2.2 章节内子目录规范

**规则**：
- 每个章节根据内容逻辑创建子目录
- 子目录名使用**小写英文**，单词间用下划线分隔
- 建议3-5个子目录，不宜过多

**示例**：

```bash
# 第5章（实验结果）按模型分类
chapter5/
├── svm/          # SVM相关图表
├── lstm/         # BiLSTM相关图表
└── comparison/   # 对比分析图表

# 第6章（可解释性）按方法分类
chapter6/
├── attention/    # 注意力可视化
├── lime/         # LIME局部解释
└── shap/         # SHAP全局分析

# 第3章（方法论）按方法类型分类（建议）
chapter3/
├── preprocessing/   # 数据预处理流程图
├── architecture/    # 模型架构图
└── training/        # 训练流程图
```

---

## 3. 文件命名规范

### 3.1 基本格式

```
figX-Y_description.{pdf,png}
```

**组成部分**：
- `fig`: 固定前缀，表示"figure"
- `X`: 章节编号（1-7）
- `Y`: 图表在该章节内的序号（1, 2, 3...）
- `description`: 简短英文描述，使用下划线分隔单词
- `.pdf` / `.png`: 双格式，分别用于打印和电子版

### 3.2 命名示例

**✅ 正确示例**：

```bash
# 第5章
fig5-1_svm_confusion_matrix.pdf
fig5-1_svm_confusion_matrix.png
fig5-2_svm_roc_curve.pdf
fig5-5_lstm_training_curves.png
fig5-8_model_comparison_metrics.pdf

# 第6章
fig6-1_attention_across_layers.pdf
fig6-9_lime_top_features.png
fig6-10_word_importance_example.pdf
```

**❌ 错误示例**：

```bash
# 不规范：缺少章节编号
fig1_confusion_matrix.png          ❌

# 不规范：大小写混乱
Fig5-1_SVM_Matrix.png              ❌

# 不规范：使用中文或空格
fig5-1_SVM 混淆矩阵.png             ❌
fig5-1_svm confusion matrix.png    ❌

# 不规范：只有单一格式
fig5-1_svm_confusion_matrix.png    ❌ (缺少PDF)
```

### 3.3 描述词规范

**描述部分（description）应该**：
- 使用小写英文字母
- 单词间用下划线 `_` 分隔
- 简洁明了（2-5个单词）
- 反映图表核心内容

**常用描述词汇**：

| 类型 | 推荐词汇 |
|-----|---------|
| **矩阵/表格** | `confusion_matrix`, `comparison_table`, `summary_matrix` |
| **曲线图** | `training_curves`, `roc_curve`, `loss_curve`, `accuracy_trend` |
| **分布图** | `distribution`, `histogram`, `density_plot` |
| **对比图** | `comparison`, `vs_comparison`, `model_comparison` |
| **架构图** | `architecture`, `pipeline`, `workflow`, `structure` |
| **热力图** | `heatmap`, `attention_heatmap`, `correlation_heatmap` |
| **重要性图** | `importance`, `feature_importance`, `weight_distribution` |

### 3.4 特殊文件命名

**HTML交互式可视化**：

```bash
# LIME示例
lime_positive_example.html       # 正面评论解释
lime_negative_example.html       # 负面评论解释
lime_misclassified_example.html  # 误分类案例

# SHAP示例
shap_summary_plot.html
shap_force_plot.html
```

**截图文件**（从HTML生成）：

```bash
# 放在子目录 screenshots/ 下
lime/screenshots/
├── positive_example_screenshot.png
├── negative_example_screenshot.png
└── misclassified_example_screenshot.png
```

---

## 4. Markdown引用规范

### 4.1 基本语法

```markdown
![图X.Y 图表标题](../figures/chapterX/subdir/figX-Y_description.png)

*图X.Y：详细图注说明。包括图表内容、关键发现、数据来源等。*
```

### 4.2 完整示例

```markdown
### 5.2.3 性能结果与混淆矩阵分析

图5.1展示了SVM的混淆矩阵，表5.2给出具体数值：

![图5.1 SVM混淆矩阵](../figures/chapter5/svm/fig5-1_svm_confusion_matrix.png)

*图5.1：SVM模型的混淆矩阵。颜色深度表示样本数量，对角线为正确分类。TN=1102, FP=148, FN=161, TP=1089，总体准确率87.64%。*

**关键发现**：

1. **类别平衡性**：负面类的精确率(87.25%)和正面类的精确率(88.04%)相近...
```

### 4.3 引用规范要点

1. **相对路径**: 始终使用 `../figures/` 相对路径（从 `chapters/` 目录出发）
2. **PNG格式**: Markdown中引用PNG格式（电子版兼容性好）
3. **图号格式**: "图X.Y" 使用中文，与论文正文一致
4. **图注**: 必须提供详细图注，包括：
   - 图表内容简述
   - 关键数据点
   - 主要发现
   - 数据来源（如有必要）

### 4.4 LaTeX引用规范（备用）

如需转换为LaTeX格式：

```latex
\begin{figure}[htbp]
    \centering
    \includegraphics[width=0.85\textwidth]{figures/chapter5/svm/fig5-1_svm_confusion_matrix.pdf}
    \caption{SVM模型的混淆矩阵。颜色深度表示样本数量，对角线为正确分类。}
    \label{fig:svm_confusion_matrix}
\end{figure}

如图~\ref{fig:svm_confusion_matrix}所示，SVM在测试集上取得了87.64\%的准确率...
```

---

## 5. 图表质量标准

### 5.1 分辨率要求

| 格式 | 分辨率 | 用途 | 备注 |
|-----|-------|------|------|
| **PDF** | 矢量图 | 打印、正式出版 | 优先格式，无损缩放 |
| **PNG** | 300 DPI | 电子版、在线阅读 | 位图格式，通用性好 |

### 5.2 尺寸规范

**推荐尺寸**（单位：厘米）：

| 图表类型 | 宽度 | 高度 | 适用场景 |
|---------|-----|------|---------|
| **单栏图** | 8-10 cm | 6-8 cm | 小型图表、局部细节 |
| **双栏图** | 16-18 cm | 8-12 cm | 主要图表、对比图 |
| **全页图** | 16-18 cm | 20-24 cm | 复杂架构图、大型热力图 |

**Python设置示例**：

```python
import matplotlib.pyplot as plt

# 单栏图（8cm × 6cm）
plt.figure(figsize=(8/2.54, 6/2.54), dpi=300)

# 双栏图（16cm × 10cm）
plt.figure(figsize=(16/2.54, 10/2.54), dpi=300)

# 保存时确保DPI
plt.savefig('fig5-1_example.png', dpi=300, bbox_inches='tight')
plt.savefig('fig5-1_example.pdf', dpi=300, bbox_inches='tight')
```

### 5.3 颜色规范

**主色调**：

| 用途 | 颜色 | 十六进制 | 备注 |
|-----|------|---------|------|
| **正面情感** | 绿色/蓝色 | `#2E7D32`, `#1976D2` | 积极、成功 |
| **负面情感** | 红色/橙色 | `#D32F2F`, `#F57C00` | 警告、错误 |
| **中性** | 灰色 | `#757575`, `#BDBDBD` | 背景、辅助 |
| **强调** | 深蓝 | `#0D47A1` | 标题、重点 |

**色盲友好**：
- 避免单纯依赖红绿对比
- 使用形状、纹理、标签辅助区分
- 测试工具：[Coblis Color Blindness Simulator](https://www.color-blindness.com/coblis-color-blindness-simulator/)

### 5.4 字体规范

| 元素 | 字体大小 | 字重 | 示例 |
|-----|---------|------|------|
| **标题** | 14 pt | Bold | "SVM混淆矩阵" |
| **轴标签** | 12 pt | Regular | "预测标签", "真实标签" |
| **刻度标签** | 10 pt | Regular | "0.0", "0.5", "1.0" |
| **图注** | 10 pt | Regular | 文本说明 |
| **图例** | 10 pt | Regular | "训练集", "验证集" |

**字体选择**：
- **英文**: Arial, Helvetica, DejaVu Sans
- **中文**: SimHei (黑体), SimSun (宋体), 思源黑体
- **代码**: Courier New, Consolas, Monospace

```python
# Matplotlib字体设置
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
```

### 5.5 布局与边距

**关键要求**：
- 图表内容与边框保持适当间距（避免裁切）
- 使用 `bbox_inches='tight'` 自动调整边距
- 确保图例不遮挡数据
- 轴标签完整可见

```python
# 保存时自动调整布局
plt.tight_layout()
plt.savefig('figure.png', dpi=300, bbox_inches='tight', pad_inches=0.1)
```

---

## 6. 各章节图表清单

### 6.1 第5章：实验结果 (8张图)

| 图号 | 文件名 | 路径 | 内容简述 |
|-----|--------|------|---------|
| **5.1** | `fig5-1_svm_confusion_matrix` | `chapter5/svm/` | SVM混淆矩阵，准确率87.64% |
| **5.2** | `fig5-2_svm_roc_curve` | `chapter5/svm/` | SVM的ROC曲线，AUC=0.9472 |
| **5.3** | `fig5-3_svm_feature_importance` | `chapter5/svm/` | Top 15正负面特征词权重 |
| **5.5** | `fig5-5_lstm_training_curves` | `chapter5/lstm/` | BiLSTM训练/验证曲线 |
| **5.6** | `fig5-6_lstm_confusion_matrix` | `chapter5/lstm/` | BiLSTM混淆矩阵，准确率85.48% |
| **5.7** | `fig5-7_lstm_roc_curve` | `chapter5/lstm/` | BiLSTM的ROC曲线，AUC=0.9351 |
| **5.8** | `fig5-8_model_comparison_metrics` | `chapter5/comparison/` | 三模型性能对比雷达图 |
| **5.9** | `fig5-9_model_comparison_confusion_matrices` | `chapter5/comparison/` | 三模型混淆矩阵并排对比 |

**数据来源**：
- 原始目录：`results/plots/`
- 生成脚本：`scripts/train_lstm.py`, `scripts/model_comparison.py`
- 生成Notebooks：`notebooks/03_svm_baseline.ipynb`, `notebooks/04_lstm_baseline.ipynb`

### 6.2 第6章：可解释性分析 (10张图 + 3个HTML)

| 图号 | 文件名 | 路径 | 内容简述 |
|-----|--------|------|---------|
| **6.1** | `fig6-1_attention_across_layers` | `chapter6/attention/` | BERT 12层注意力演化曲线 |
| **6.2** | `fig6-2_layer_comparison` | `chapter6/attention/` | 第1/6/12层注意力对比 |
| **6.3** | `fig6-3_head_importance_analysis` | `chapter6/attention/` | 注意力头重要性分析 |
| **6.4** | `fig6-4_positive_vs_negative_attention` | `chapter6/attention/` | 正负情感注意力模式对比 |
| **6.5** | `fig6-5_attention_heatmap_positive` | `chapter6/attention/` | 正面评论注意力热力图 |
| **6.6** | `fig6-6_top_attended_tokens` | `chapter6/attention/` | 最高注意力词汇分布 |
| **6.7** | `fig6-7_all_heads_sample_0` | `chapter6/attention/` | 所有12头注意力可视化 |
| **6.8** | `fig6-8_heatmap_sample_0_last_layer` | `chapter6/attention/` | 最后层高分辨率热力图 |
| **6.9** | `fig6-9_lime_top_features` | `chapter6/lime/` | LIME Top 20特征权重 |
| **6.10** | `fig6-10_word_importance_example` | `chapter6/shap/` | SHAP词级重要性示例 |

**HTML可视化**（位于 `chapter6/lime/`）：
- `lime_positive_example.html` - 正面评论LIME解释
- `lime_negative_example.html` - 负面评论LIME解释
- `lime_misclassified_example.html` - 误分类案例解释

**数据来源**：
- 原始目录：`results/interpretability/`
- 生成Notebooks：`notebooks/10_attention_visualization.ipynb`, `notebooks/11_lime_explanations.ipynb`, `notebooks/12_shap_analysis.ipynb`

---

## 7. 维护指南

### 7.1 添加新图表

**步骤**：

1. **确定章节和子目录**
   ```bash
   # 例如：添加第3章架构图
   mkdir -p docs/tcc/figures/chapter3/architecture
   ```

2. **生成图表（双格式）**
   ```python
   # 在Jupyter Notebook或脚本中
   plt.savefig('docs/tcc/figures/chapter3/architecture/fig3-1_bert_architecture.png', 
               dpi=300, bbox_inches='tight')
   plt.savefig('docs/tcc/figures/chapter3/architecture/fig3-1_bert_architecture.pdf', 
               dpi=300, bbox_inches='tight')
   ```

3. **在Markdown中引用**
   ```markdown
   ![图3.1 BERT模型架构](../figures/chapter3/architecture/fig3-1_bert_architecture.png)
   
   *图3.1：BERT-base模型的完整架构。包含12层Transformer编码器...*
   ```

4. **更新README.md**
   - 在 `docs/tcc/figures/README.md` 中添加新图表索引
   - 更新统计数据（总图表数）

### 7.2 修改现有图表

**步骤**：

1. **修改源代码/Notebook** - 更新生成图表的代码
2. **重新生成图表** - 确保双格式（PDF + PNG）
3. **覆盖旧文件** - 保持文件名不变
4. **验证引用** - 确认Markdown中的路径仍正确
5. **更新图注** - 如果内容变化，同步更新图注说明

### 7.3 批量重命名

如需批量重命名（例如调整图号顺序）：

```bash
# 使用脚本批量重命名（谨慎操作）
cd docs/tcc/figures/chapter5/svm/

# 重命名示例：fig5-1 → fig5-2
mv fig5-1_svm_confusion_matrix.png fig5-2_svm_confusion_matrix.png
mv fig5-1_svm_confusion_matrix.pdf fig5-2_svm_confusion_matrix.pdf

# 同步更新Markdown引用（使用sed）
cd ../../chapters/
sed -i 's/fig5-1_svm_confusion_matrix/fig5-2_svm_confusion_matrix/g' chapter5_Experimental_Results.md
```

**⚠️ 重要提醒**：
- 批量操作前务必备份
- 使用Git版本控制跟踪变更
- 重命名后全文搜索验证所有引用已更新

### 7.4 质量检查清单

在提交论文前，使用以下清单检查：

- [ ] 所有图表均有PDF和PNG双格式
- [ ] 文件命名符合 `figX-Y_description.{pdf,png}` 规范
- [ ] PNG分辨率达到300 DPI
- [ ] 图表尺寸适合论文版面（8-18cm宽度）
- [ ] 图表颜色在黑白打印时仍可区分
- [ ] 所有图表在正文中被引用
- [ ] 每个图表都有完整的图注说明
- [ ] README.md索引已更新
- [ ] 子目录结构清晰合理
- [ ] 无冗余或重复文件

**自动化检查脚本**：

```bash
#!/bin/bash
# 检查PDF和PNG配对完整性

cd docs/tcc/figures/

for pdf in $(find . -name "*.pdf"); do
    png="${pdf%.pdf}.png"
    if [ ! -f "$png" ]; then
        echo "❌ 缺少PNG: $png"
    fi
done

for png in $(find . -name "*.png"); do
    pdf="${png%.png}.pdf"
    if [ ! -f "$pdf" ]; then
        echo "❌ 缺少PDF: $pdf"
    fi
done

echo "✓ 检查完成"
```

### 7.5 版本控制

**Git提交规范**：

```bash
# 添加新图表
git add docs/tcc/figures/chapter5/svm/fig5-1_*
git commit -m "docs: add SVM confusion matrix figure (fig5-1)"

# 更新现有图表
git add docs/tcc/figures/chapter5/svm/fig5-1_*
git commit -m "docs: update SVM confusion matrix with corrected data"

# 批量添加章节图表
git add docs/tcc/figures/chapter5/
git commit -m "docs: add all Chapter 5 figures (8 figures total)"
```

**Git忽略规则**（`.gitignore`）：

```gitignore
# 临时生成的图表（未确认）
docs/tcc/figures/**/*_draft.*
docs/tcc/figures/**/*_temp.*

# 超大文件（如有）
docs/tcc/figures/**/*.psd
docs/tcc/figures/**/*.ai
```

---

## 8. 常见问题 (FAQ)

### Q1: 为什么需要PDF和PNG双格式？

**A**: 
- **PDF**：矢量格式，打印无损，适合正式出版
- **PNG**：位图格式，兼容性好，适合电子版和在线阅读
- 不同场景使用不同格式，确保最佳效果

### Q2: 如何确保图表在黑白打印时仍可读？

**A**:
- 使用**形状**和**纹理**辅助颜色（如实线、虚线）
- 避免单纯依赖颜色区分（如红绿）
- 添加**标签**直接标注关键元素
- 测试：打印为灰度PDF预览效果

### Q3: 图表过大如何优化？

**A**:
- PNG超过500KB：降低DPI（如250）或压缩工具（如`pngquant`）
- PDF超过1MB：简化图表元素，减少数据点
- 使用矢量格式代替位图（如SVG → PDF）

```bash
# PNG压缩示例
pngquant --quality=80-95 input.png --output compressed.png
```

### Q4: Markdown预览图片不显示？

**A**:
- 检查路径：确保从 `chapters/` 到 `figures/` 的相对路径正确
- 正确格式：`../figures/chapter5/svm/fig5-1_svm_confusion_matrix.png`
- 常见错误：绝对路径、路径中有空格、中文字符

### Q5: 如何生成论文级别的高质量图表？

**A**:
```python
import matplotlib.pyplot as plt
import seaborn as sns

# 设置论文风格
sns.set_style('whitegrid')
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# 创建图表
fig, ax = plt.subplots(figsize=(16/2.54, 10/2.54))  # 16cm × 10cm
# ... 绘图代码 ...

# 保存高质量图表
plt.tight_layout()
plt.savefig('fig5-1_example.png', dpi=300, bbox_inches='tight')
plt.savefig('fig5-1_example.pdf', dpi=300, bbox_inches='tight')
plt.close()
```

---

## 9. 参考资源

### 9.1 内部文档

- **总索引**: `docs/tcc/figures/README.md` - 所有图表的详细列表
- **开发指南**: `AGENTS.md` - AI开发规范和工作流程
- **项目文档**: `docs/tcc/main.md` - TCC主文档

### 9.2 外部资源

**数据可视化最佳实践**：
- [Nature Figure Guidelines](https://www.nature.com/nature/for-authors/formatting-guide)
- [IEEE Figure Guidelines](https://www.ieee.org/publications/services/graphic-guideline.html)
- [Matplotlib Gallery](https://matplotlib.org/stable/gallery/index.html)

**颜色工具**：
- [ColorBrewer](https://colorbrewer2.org/) - 色盲友好配色方案
- [Coolors](https://coolors.co/) - 配色生成器
- [Adobe Color](https://color.adobe.com/) - 专业配色工具

**图像处理**：
- [ImageMagick](https://imagemagick.org/) - 批量图像处理
- [Inkscape](https://inkscape.org/) - 矢量图编辑
- [GIMP](https://www.gimp.org/) - 开源图像编辑

---

## 10. 变更日志

| 版本 | 日期 | 变更内容 | 作者 |
|-----|------|---------|------|
| **1.0** | 2026-02-02 | 初始版本，覆盖第5章和第6章规范 | 秦嘉鹏 |

---

## 11. 联系方式

如有疑问或建议，请联系：

- **作者**: 秦嘉鹏
- **邮箱**: [待填写]
- **机构**: 里约热内卢联邦大学(UFRJ)
- **项目**: IMDB情感分析TCC论文

---

**文档结束**

*本规范文档是TCC论文图表管理的权威指南，所有贡献者应严格遵守。*
