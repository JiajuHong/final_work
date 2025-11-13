"""
绘制所有模型的训练曲线
Plot training curves for all models from experiment results
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
import json
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300


def plot_all_training_curves(results_path='results/all_experiments.json', save_dir='results/plots'):
    """
    绘制所有模型的训练曲线

    Args:
        results_path: 实验结果JSON文件路径
        save_dir: 保存图片的目录
    """
    # 加载实验结果
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 定义颜色方案
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    # 1. 绘制所有模型的训练损失对比
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        train_loss = exp_data['train_history']['loss']
        epochs = range(1, len(train_loss) + 1)
        plt.plot(epochs, train_loss, marker='o', linewidth=2.5,
                label=exp_name, color=colors[idx], alpha=0.8)

    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Training Loss', fontsize=13, fontweight='bold')
    plt.title('Training Loss Comparison', fontsize=15, fontweight='bold')
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    # 2. 绘制所有模型的验证损失对比
    plt.subplot(1, 2, 2)
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        test_loss = exp_data['test_history']['loss']
        epochs = range(1, len(test_loss) + 1)
        plt.plot(epochs, test_loss, marker='s', linewidth=2.5,
                label=exp_name, color=colors[idx], alpha=0.8)

    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Validation Loss', fontsize=13, fontweight='bold')
    plt.title('Validation Loss Comparison', fontsize=15, fontweight='bold')
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'all_models_loss_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✓ Loss comparison plot saved to: {save_path}")
    plt.show()

    # 3. 绘制所有模型的训练准确率对比
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        train_acc = exp_data['train_history']['acc']
        epochs = range(1, len(train_acc) + 1)
        plt.plot(epochs, train_acc, marker='o', linewidth=2.5,
                label=exp_name, color=colors[idx], alpha=0.8)

    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Training Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Training Accuracy Comparison', fontsize=15, fontweight='bold')
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim([0, 105])
    plt.tight_layout()

    # 4. 绘制所有模型的验证准确率对比
    plt.subplot(1, 2, 2)
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        test_acc = exp_data['test_history']['acc']
        epochs = range(1, len(test_acc) + 1)
        plt.plot(epochs, test_acc, marker='s', linewidth=2.5,
                label=exp_name, color=colors[idx], alpha=0.8)

    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Validation Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Validation Accuracy Comparison', fontsize=15, fontweight='bold')
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim([80, 105])
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'all_models_accuracy_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✓ Accuracy comparison plot saved to: {save_path}")
    plt.show()

    # 5. 绘制每个模型的单独训练曲线（2x2子图）
    for exp_name, exp_data in results.items():
        fig = plt.figure(figsize=(14, 10))

        train_loss = exp_data['train_history']['loss']
        train_acc = exp_data['train_history']['acc']
        test_loss = exp_data['test_history']['loss']
        test_acc = exp_data['test_history']['acc']
        epochs = range(1, len(train_loss) + 1)

        # 训练损失
        plt.subplot(2, 2, 1)
        plt.plot(epochs, train_loss, 'b-o', linewidth=2.5, markersize=8, label='Training Loss')
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Loss', fontsize=12, fontweight='bold')
        plt.title('Training Loss', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')

        # 验证损失
        plt.subplot(2, 2, 2)
        plt.plot(epochs, test_loss, 'r-s', linewidth=2.5, markersize=8, label='Validation Loss')
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Loss', fontsize=12, fontweight='bold')
        plt.title('Validation Loss', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')

        # 训练准确率
        plt.subplot(2, 2, 3)
        plt.plot(epochs, train_acc, 'b-o', linewidth=2.5, markersize=8, label='Training Accuracy')
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('Training Accuracy', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.ylim([0, 105])

        # 验证准确率
        plt.subplot(2, 2, 4)
        plt.plot(epochs, test_acc, 'r-s', linewidth=2.5, markersize=8, label='Validation Accuracy')
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('Validation Accuracy', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.ylim([80, 105])

        # 添加总标题
        fig.suptitle(f'{exp_name} - Training Curves', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])

        # 保存单独的模型图
        model_name = exp_data['model_name']
        save_path = os.path.join(save_dir, f'{model_name}_training_curves.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"✓ {exp_name} curves saved to: {save_path}")
        plt.show()

    # 6. 绘制综合对比图（Loss和Accuracy在同一张图）
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 训练损失
    ax = axes[0, 0]
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        train_loss = exp_data['train_history']['loss']
        epochs = range(1, len(train_loss) + 1)
        ax.plot(epochs, train_loss, marker='o', linewidth=2.5,
               label=exp_name, color=colors[idx], alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')

    # 验证损失
    ax = axes[0, 1]
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        test_loss = exp_data['test_history']['loss']
        epochs = range(1, len(test_loss) + 1)
        ax.plot(epochs, test_loss, marker='s', linewidth=2.5,
               label=exp_name, color=colors[idx], alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')

    # 训练准确率
    ax = axes[1, 0]
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        train_acc = exp_data['train_history']['acc']
        epochs = range(1, len(train_acc) + 1)
        ax.plot(epochs, train_acc, marker='o', linewidth=2.5,
               label=exp_name, color=colors[idx], alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([0, 105])

    # 验证准确率
    ax = axes[1, 1]
    for idx, (exp_name, exp_data) in enumerate(results.items()):
        test_acc = exp_data['test_history']['acc']
        epochs = range(1, len(test_acc) + 1)
        ax.plot(epochs, test_acc, marker='s', linewidth=2.5,
               label=exp_name, color=colors[idx], alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
    ax.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([80, 105])

    fig.suptitle('All Models Training Curves Comparison', fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    save_path = os.path.join(save_dir, 'all_models_comprehensive_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✓ Comprehensive comparison plot saved to: {save_path}")
    plt.show()

    # 7. 绘制最佳准确率对比条形图
    plt.figure(figsize=(12, 7))

    exp_names = list(results.keys())
    best_accuracies = [results[name]['best_accuracy'] for name in exp_names]

    # 创建条形图
    bars = plt.bar(range(len(exp_names)), best_accuracies,
                   color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)

    # 在条形上添加数值标签
    for i, (bar, acc) in enumerate(zip(bars, best_accuracies)):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                f'{acc:.2f}%', ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    plt.xlabel('Model', fontsize=13, fontweight='bold')
    plt.ylabel('Best Validation Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Best Validation Accuracy Comparison', fontsize=15, fontweight='bold')
    plt.xticks(range(len(exp_names)), exp_names, rotation=15, ha='right', fontsize=10)
    plt.ylim([95, 100.5])
    plt.grid(True, axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'best_accuracy_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✓ Best accuracy comparison plot saved to: {save_path}")
    plt.show()

    print(f"\n{'='*60}")
    print("所有图表生成完成！All plots generated successfully!")
    print(f"保存位置 / Save location: {save_dir}")
    print(f"{'='*60}\n")

    # 打印统计信息
    print("模型性能统计 / Model Performance Statistics:")
    print("-" * 60)
    for exp_name, exp_data in results.items():
        best_acc = exp_data['best_accuracy']
        final_train_acc = exp_data['train_history']['acc'][-1]
        final_test_acc = exp_data['test_history']['acc'][-1]
        print(f"{exp_name}:")
        print(f"  Best Validation Accuracy: {best_acc:.2f}%")
        print(f"  Final Training Accuracy: {final_train_acc:.2f}%")
        print(f"  Final Validation Accuracy: {final_test_acc:.2f}%")
        print(f"  Overfitting Gap: {final_train_acc - final_test_acc:.2f}%")
        print()


if __name__ == '__main__':
    # 绘制所有模型的训练曲线
    plot_all_training_curves(
        results_path='results/all_experiments.json',
        save_dir='results/plots'
    )

