# 快速开始指南

**IMDB Sentiment Analysis TCC Project**

**环境状态**: 🟢 **GPU完全可用！** ✨  
**最后更新**: 2026-01-31

---

## 🚀 **3分钟快速开始**

### 1. 激活环境
```bash
conda activate sentiment-analysis
```

### 2. 启动Jupyter Lab
```bash
cd /home/calf/research/sentiment-analysis2
jupyter lab --port=8888
```

### 3. 打开第一个Notebook
- 在Jupyter中打开: `notebooks/01_data_exploration.ipynb`
- 运行所有单元格
- 开始探索IMDB数据集！

---

## ⚡ **GPU加速训练**

**好消息**: RTX 5070 Ti (sm_120) 现已完全支持！

```python
# 使用GPU训练（推荐）
device = torch.device('cuda')
model = model.to(device)

# 性能提升：12-24倍！
# BERT微调：30-60分钟（而非6-12小时）
# 批量大小：可用64-128（而非8-16）
```

---

## 📁 **项目结构**

```
sentiment-analysis2/
├── notebooks/           # Jupyter notebooks（按顺序执行）
│   └── 01_data_exploration.ipynb  ✅ 已创建
├── src/                 # 可重用Python模块
│   ├── data/           # 数据加载和预处理
│   ├── models/         # 模型定义
│   ├── training/       # 训练工具
│   ├── evaluation/     # 评估指标
│   ├── interpretability/  # 可解释性工具（重点）
│   └── utils/          # 工具函数（GPU, seed等）
├── tests/              # 测试文件
├── data/raw/           # 数据集（已解压）
├── results/            # 实验结果
└── docs/               # 文档
```

---

## 💡 **常用命令**

### 运行测试
```bash
# 快速测试
pytest tests/ -v -m "not slow"

# 完整测试
pytest tests/ -v --cov=src --cov-report=html
```

### 代码格式化
```bash
# Format所有代码
black src/ tests/ scripts/*.py

# 排序imports
isort src/ tests/

# Lint检查
flake8 src/ tests/
```

### 训练模型（示例）
```python
# 在notebook或Python脚本中
from transformers import BertForSequenceClassification
import torch

# 使用CPU（因为GPU不兼容）
device = torch.device('cpu')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model = model.to(device)

# 开始训练...
```

---

## 🎉 **环境配置**

### ✅ GPU完全可用！
- **Python**: 3.14.2（最新稳定版）
- **PyTorch**: 2.10.0+cu130（支持sm_120）
- **CUDA**: 13.0
- **GPU**: NVIDIA GeForce RTX 5070 Ti (17.09 GB)
- **性能**: 31.5 TFLOPS, 115K samples/s

### 🚀 GPU性能
- BERT推理: **0.18秒**（CPU需2秒）
- 矩阵乘法: **0.008秒**（CPU需1秒）
- 训练加速: **12-24倍**

---

## 📊 **数据集信息**

- **训练集**: 25,000条标注评论（`data/raw/labeledTrainData.tsv`）
- **测试集**: 25,000条评论（`data/raw/testData.tsv`）
- **无标注**: 50,000条评论（`data/raw/unlabeledTrainData.tsv`）
- **类别**: 平衡（50% positive, 50% negative）
- **平均长度**: ~230 words
- **推荐max_length**: 512 (covers 99% reviews)

---

## 🎓 **TCC研究重点**

### 主要目标（按优先级）
1. **可解释性**（PRIMARY）
   - Attention visualization
   - LIME explanations
   - SHAP values
   - Adversarial robustness

2. **模型对比**（SECONDARY）
   - SVM, Random Forest
   - LSTM, BiLSTM
   - BERT, RoBERTa, DistilBERT

3. **计算效率**（REFERENCE）
   - Training time
   - Memory usage

### 推荐工作流
1. Notebooks 01-02: 数据探索和预处理
2. Notebooks 03-04: 基线模型（SVM, LSTM）
3. Notebooks 05-08: Transformer模型（BERT, RoBERTa）
4. Notebook 09: 模型对比
5. **Notebooks 10-12: 可解释性分析**（重点）
6. Notebook 13: 错误分析
7. Notebook 14: 最终结果整理

---

## 📚 **文档链接**

- **完整指南**: [AGENTS.md](./AGENTS.md) - AI助手详细指南（300+行）
- **安装报告**: [SETUP_REPORT.md](./SETUP_REPORT.md) - 环境搭建完整报告
- **项目README**: [README.md](./README.md) - 项目概述
- **研究笔记**: [docs/notes.md](./docs/notes.md) - 实验日志和TODO

---

## 🆘 **遇到问题？**

### 环境问题
```bash
# 检查环境是否激活
conda env list  # 应该看到 * 在 sentiment-analysis 旁边

# 重新激活
conda activate sentiment-analysis

# 验证PyTorch
python -c "import torch; print(torch.__version__)"  # 应显示 2.5.1
```

### 导入错误
```bash
# 重新安装项目包
pip install -e .

# 验证安装
python -c "from src.utils.seed import set_seed; set_seed(42); print('OK')"
```

### GPU错误（预期）
```
RuntimeError: CUDA error: no kernel image is available
```
**解决**: 使用 `device = torch.device('cpu')` - 这是预期行为

---

## 🎯 **下一步**

1. ✅ 激活环境: `conda activate sentiment-analysis`
2. ✅ 启动Jupyter: `jupyter lab --port=8888`
3. ✅ 打开: `notebooks/01_data_exploration.ipynb`
4. ✅ 运行所有单元格，查看数据分析
5. ✅ 继续到notebook 02进行数据预处理

**祝研究顺利！** 🚀

---

**最后更新**: 2026-01-31  
**状态**: 🟢 环境就绪，可以开始工作
