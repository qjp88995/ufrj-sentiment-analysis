#!/bin/bash
# 自动复制图表文件到TCC文档目录
# 使用方法: bash copy_figures.sh

set -e  # 遇到错误立即退出

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SRC_DIR="$PROJECT_ROOT/results/interpretability"
DEST_DIR="$PROJECT_ROOT/docs/tcc/figures/chapter6"

echo "=========================================="
echo "TCC图表文件复制脚本"
echo "=========================================="
echo "源目录: $SRC_DIR"
echo "目标目录: $DEST_DIR"
echo ""

# 确保目标目录存在
mkdir -p "$DEST_DIR"/{attention,lime/screenshots,shap}

# 复制注意力图表（8组，16个文件）
echo "[1/3] 复制注意力图表..."
cp "$SRC_DIR/attention/attention_across_layers.pdf" "$DEST_DIR/attention/fig6-1_attention_across_layers.pdf"
cp "$SRC_DIR/attention/attention_across_layers.png" "$DEST_DIR/attention/fig6-1_attention_across_layers.png"

cp "$SRC_DIR/attention/layer_comparison.pdf" "$DEST_DIR/attention/fig6-2_layer_comparison.pdf"
cp "$SRC_DIR/attention/layer_comparison.png" "$DEST_DIR/attention/fig6-2_layer_comparison.png"

cp "$SRC_DIR/attention/head_importance_analysis.pdf" "$DEST_DIR/attention/fig6-3_head_importance_analysis.pdf"
cp "$SRC_DIR/attention/head_importance_analysis.png" "$DEST_DIR/attention/fig6-3_head_importance_analysis.png"

cp "$SRC_DIR/attention/positive_vs_negative_attention.pdf" "$DEST_DIR/attention/fig6-4_positive_vs_negative_attention.pdf"
cp "$SRC_DIR/attention/positive_vs_negative_attention.png" "$DEST_DIR/attention/fig6-4_positive_vs_negative_attention.png"

cp "$SRC_DIR/attention/attention_heatmap_positive.pdf" "$DEST_DIR/attention/fig6-5_attention_heatmap_positive.pdf"
cp "$SRC_DIR/attention/attention_heatmap_positive.png" "$DEST_DIR/attention/fig6-5_attention_heatmap_positive.png"

cp "$SRC_DIR/attention/top_attended_tokens.pdf" "$DEST_DIR/attention/fig6-6_top_attended_tokens.pdf"
cp "$SRC_DIR/attention/top_attended_tokens.png" "$DEST_DIR/attention/fig6-6_top_attended_tokens.png"

cp "$SRC_DIR/attention/all_heads_sample_0.pdf" "$DEST_DIR/attention/fig6-7_all_heads_sample_0.pdf"
cp "$SRC_DIR/attention/all_heads_sample_0.png" "$DEST_DIR/attention/fig6-7_all_heads_sample_0.png"

cp "$SRC_DIR/attention/heatmap_sample_0_last_layer.pdf" "$DEST_DIR/attention/fig6-8_heatmap_sample_0_last_layer.pdf"
cp "$SRC_DIR/attention/heatmap_sample_0_last_layer.png" "$DEST_DIR/attention/fig6-8_heatmap_sample_0_last_layer.png"

echo "✓ 注意力图表复制完成 (8组, 16个文件)"

# 复制LIME图表和HTML（5个文件）
echo "[2/3] 复制LIME图表和HTML..."
cp "$SRC_DIR/lime/lime_top_features.pdf" "$DEST_DIR/lime/fig6-9_lime_top_features.pdf"
cp "$SRC_DIR/lime/lime_top_features.png" "$DEST_DIR/lime/fig6-9_lime_top_features.png"

cp "$SRC_DIR/lime/lime_positive_example.html" "$DEST_DIR/lime/lime_positive_example.html"
cp "$SRC_DIR/lime/lime_negative_example.html" "$DEST_DIR/lime/lime_negative_example.html"
cp "$SRC_DIR/lime/lime_misclassified_example.html" "$DEST_DIR/lime/lime_misclassified_example.html"

echo "✓ LIME图表和HTML复制完成 (5个文件)"

# 复制SHAP图表（1组，2个文件）
echo "[3/3] 复制SHAP图表..."
cp "$SRC_DIR/shap/word_importance_example.pdf" "$DEST_DIR/shap/fig6-10_word_importance_example.pdf"
cp "$SRC_DIR/shap/word_importance_example.png" "$DEST_DIR/shap/fig6-10_word_importance_example.png"

echo "✓ SHAP图表复制完成 (1组, 2个文件)"

# 统计总文件数
TOTAL_FILES=$(find "$DEST_DIR" -type f | wc -l)
TOTAL_SIZE=$(du -sh "$DEST_DIR" | cut -f1)

echo ""
echo "=========================================="
echo "复制完成！"
echo "=========================================="
echo "总文件数: $TOTAL_FILES"
echo "总大小: $TOTAL_SIZE"
echo "目标目录: $DEST_DIR"
echo ""
echo "下一步:"
echo "1. 检查图表质量: ls -lh $DEST_DIR/**/*.pdf"
echo "2. 在浏览器打开HTML: firefox $DEST_DIR/lime/*.html"
echo "3. 生成表格数据: python docs/tcc/scripts/generate_tables.py"
echo "=========================================="
