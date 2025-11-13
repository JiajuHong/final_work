# Fine-Grained Image Classification

这是一个细粒度图像分类项目，用于识别同一大类下不同子类的物体（例如：区分不同种类的花卉）。

## 项目结构

```
.
├── dataset.py              # 数据集加载和预处理
├── models.py               # 模型架构定义
├── train.py                # 训练脚本
├── evaluate.py             # 评估脚本
├── run_experiments.py      # 批量实验运行
├── visualizations.py       # 结果可视化
├── utils.py                # 工具函数
├── requirements.txt        # 依赖包列表
└── data/
    └── dataset/
        ├── train/          # 训练数据集
        │   ├── 1/
        │   ├── 2/
        │   └── ...
        └── test/           # 测试数据集（原validation集）
            ├── 1/
            ├── 2/
            └── ...
```

## 数据集说明

**当前结构**：
- `train/`: 训练数据，包含102个类别的花卉图像
- `test/`: 测试数据（原来的validation集），用于模型评估

**注意**：原来的无标签test数据集已被删除，当前的test集是有标签的，用于评估模型性能。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 快速测试（5个epoch）

```bash
python run_experiments.py --mode quick
```

### 2. 训练单个模型

```bash
python train.py
```

你可以在 `train.py` 的 `if __name__ == '__main__'` 部分修改配置参数。

### 3. 评估模型

```bash
python evaluate.py
```

确保在 `evaluate.py` 中设置正确的 `checkpoint_path`。

### 4. 运行所有实验

```bash
python run_experiments.py --mode full
```

这将运行以下所有实验：
- Baseline: ResNet-50
- ResNet-50 + CBAM Attention
- Vision Transformer (ViT)
- ResNet-50 + Focal Loss
- ResNet-50 + Albumentations

## 模型架构

### 1. ResNet-50 Baseline
使用预训练的 ResNet-50 模型，替换最后的全连接层以适配数据集类别数。

### 2. ResNet-50 + CBAM
在 ResNet-50 基础上添加 CBAM（Convolutional Block Attention Module）注意力机制，帮助模型关注关键区域。

### 3. Vision Transformer (ViT)
使用 Vision Transformer 模型，利用自注意力机制捕捉图像的细粒度特征。

### 4. Focal Loss
使用 Focal Loss 损失函数来处理类别不平衡问题。

### 5. 数据增强
使用 Albumentations 库进行更强的数据增强。

## 配置参数说明

在训练脚本中可以配置以下参数：

```python
config = {
    'data_dir': 'data/dataset',           # 数据集目录
    'model_name': 'resnet50',             # 模型名称
    'batch_size': 32,                      # 批次大小
    'img_size': 224,                       # 图像大小
    'learning_rate': 1e-4,                 # 学习率
    'weight_decay': 0.01,                  # 权重衰减
    'epochs': 50,                          # 训练轮数
    'num_workers': 4,                      # 数据加载线程数
    'seed': 42,                            # 随机种子
    'save_dir': 'checkpoints',             # 模型保存目录
    'use_focal_loss': False,               # 是否使用Focal Loss
    'use_albumentations': False,           # 是否使用Albumentations
    'scheduler': 'cosine'                  # 学习率调度器
}
```

## 可视化结果

使用 `visualizations.py` 中的函数可以：
- 绘制训练曲线
- 绘制混淆矩阵
- 比较不同实验结果
- 可视化模型预测
- 分析各类别性能

示例：

```python
from visualizations import plot_training_history, plot_confusion_matrix
import json

# 加载结果
with open('results/all_experiments.json', 'r') as f:
    results = json.load(f)

# 绘制训练曲线
plot_training_history(
    train_history={'loss': [...], 'acc': [...]},
    test_history={'loss': [...], 'acc': [...]},
    save_path='results/training_curves.png'
)
```

## 主要改进点

1. **注意力机制**: CBAM模块帮助模型关注花朵的关键特征
2. **Vision Transformer**: 利用自注意力机制捕捉全局和局部特征
3. **Focal Loss**: 解决类别不平衡问题
4. **数据增强**: 使用Albumentations进行更丰富的数据增强

## 结果输出

训练完成后，会在以下目录生成结果：
- `checkpoints/`: 保存的模型权重
- `results/`: 评估结果和可视化图表

## 相关论文

- CBAM: [Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)
- Vision Transformer: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- Focal Loss: [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)

## 许可证

MIT License

