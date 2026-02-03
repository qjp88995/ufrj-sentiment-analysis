#!/usr/bin/env python3
"""
生成TCC第6章所需的CSV表格
从LIME JSON结果中提取数据
"""

import json
import pandas as pd
from pathlib import Path

# 设置路径
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
LIME_JSON = PROJECT_ROOT / 'results/interpretability/lime/lime_batch_results.json'
OUTPUT_DIR = PROJECT_ROOT / 'docs/tcc/tables/chapter6'

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def generate_table6_1_lime_top_features():
    """表6.1: LIME发现的Top正负面词汇"""
    print("生成表6.1: LIME Top特征...")
    
    with open(LIME_JSON, 'r') as f:
        data = json.load(f)
    
    # 收集所有正负面词汇及其最大权重
    pos_words = {}
    neg_words = {}
    
    for sample in data:
        for word, weight in sample['top_features']:
            if weight > 0:
                pos_words[word] = max(pos_words.get(word, weight), weight)
            else:
                neg_words[word] = min(neg_words.get(word, weight), weight)
    
    # 获取Top 10
    top_pos = sorted(pos_words.items(), key=lambda x: x[1], reverse=True)[:10]
    top_neg = sorted(neg_words.items(), key=lambda x: x[1])[:10]
    
    # 创建DataFrame
    df = pd.DataFrame({
        '排名': range(1, 11),
        '正面词汇': [w for w, _ in top_pos],
        '正面权重': [f'{s:.4f}' for _, s in top_pos],
        '负面词汇': [w for w, _ in top_neg],
        '负面权重': [f'{s:.4f}' for _, s in top_neg]
    })
    
    # 保存
    output_file = OUTPUT_DIR / 'table6-1_lime_top_features.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✓ 已保存: {output_file}")
    print(f"  Top正面词: {top_pos[0][0]} ({top_pos[0][1]:.4f})")
    print(f"  Top负面词: {top_neg[0][0]} ({top_neg[0][1]:.4f})")
    
    return df


def generate_table6_2_methods_comparison():
    """表6.2: 三种可解释性方法对比"""
    print("\n生成表6.2: 方法对比...")
    
    data = {
        '维度': ['理论基础', '分析粒度', '计算复杂度', '解释范围', '主要优势', '主要局限'],
        'Attention': [
            '内部机制',
            'Token级',
            '低（内置）',
            '模型内部',
            '直观可视化，无额外计算',
            '仅显示关注位置，不等于因果'
        ],
        'LIME': [
            '局部线性近似',
            '词汇级',
            '中（1000次扰动）',
            '单个预测',
            '易于理解，模型无关',
            '局部近似，可能不稳定'
        ],
        'SHAP': [
            'Shapley值（博弈论）',
            '词汇级',
            '高（O(2^n)需近似）',
            '全局模式',
            '理论保证，边际贡献',
            '计算开销大，需简化'
        ]
    }
    
    df = pd.DataFrame(data)
    
    output_file = OUTPUT_DIR / 'table6-2_methods_comparison.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✓ 已保存: {output_file}")
    
    return df


def generate_table6_3_attention_statistics():
    """表6.3: 注意力权重统计（可选，从已知数据手动创建）"""
    print("\n生成表6.3: 注意力统计...")
    
    data = {
        '情感类别': ['正面', '正面', '正面', '负面', '负面', '负面'],
        '词汇': ['fantastic', 'brilliant', 'loved', 'awful', 'terrible', 'boring'],
        '平均注意力权重': [0.046, 0.046, 0.037, 0.095, 0.091, 0.066],
        '样本数': [50, 50, 50, 50, 50, 50]
    }
    
    df = pd.DataFrame(data)
    
    output_file = OUTPUT_DIR / 'table6-3_attention_statistics.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✓ 已保存: {output_file}")
    
    return df


def main():
    print("=" * 60)
    print("TCC第6章 - 数据表格生成")
    print("=" * 60)
    
    # 生成所有表格
    df1 = generate_table6_1_lime_top_features()
    df2 = generate_table6_2_methods_comparison()
    df3 = generate_table6_3_attention_statistics()
    
    print("\n" + "=" * 60)
    print("所有表格生成完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)
    
    # 显示表6.1预览
    print("\n【表6.1预览】")
    print(df1.to_string(index=False))


if __name__ == '__main__':
    main()
