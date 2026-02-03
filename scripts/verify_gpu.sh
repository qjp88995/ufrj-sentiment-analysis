#!/bin/bash

# GPU功能验证脚本
# 用于快速检查GPU是否正常工作

echo "============================================================"
echo "GPU功能验证"
echo "============================================================"
echo ""

# 检查conda环境
if ! conda info --envs | grep -q "sentiment-analysis"; then
    echo "❌ 环境 sentiment-analysis 不存在"
    echo "   请运行: conda env create -f environment_new_pytorch2.10.0_python3.14.yml"
    exit 1
fi

echo "✓ Conda环境存在"
echo ""

# 激活环境并运行测试
conda run -n sentiment-analysis python << 'EOF'
import sys
import torch

print("【系统信息】")
print(f"  Python: {sys.version.split()[0]}")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA: {torch.version.cuda}")
print()

print("【GPU检测】")
if not torch.cuda.is_available():
    print("  ❌ CUDA不可用")
    sys.exit(1)

print(f"  ✓ CUDA可用")
print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
props = torch.cuda.get_device_properties(0)
print(f"  ✓ CUDA Capability: sm_{props.major}{props.minor}")
print(f"  ✓ GPU内存: {props.total_memory / 1e9:.2f} GB")
print()

print("【GPU操作测试】")
try:
    # 创建GPU张量
    t = torch.rand(1000, 1000, device='cuda')
    # 矩阵乘法
    r = torch.matmul(t, t)
    torch.cuda.synchronize()
    print("  ✓ GPU张量操作成功")
    print("  ✓ 矩阵乘法成功")
    print()
    print("🎉 GPU完全可用！可以开始训练！")
except Exception as e:
    print(f"  ❌ GPU操作失败: {e}")
    sys.exit(1)

print()
print("=" * 60)
print("下一步:")
print("1. 运行: jupyter lab --port=8888")
print("2. 打开: notebooks/01_data_exploration.ipynb")
print("3. 开始GPU加速训练！")
print("=" * 60)
EOF

# 检查退出码
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 所有检查通过！"
    exit 0
else
    echo ""
    echo "❌ 验证失败，请查看上方错误信息"
    exit 1
fi
