"""
Visualization utilities for training results and model analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os
from sklearn.metrics import confusion_matrix
import torch
from torchvision import transforms
from PIL import Image


def plot_training_history(train_history, test_history, save_path=None):
    """
    Plot training and validation loss/accuracy curves

    Args:
        train_history: Dictionary with 'loss' and 'acc' keys
        test_history: Dictionary with 'loss' and 'acc' keys
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_history['loss']) + 1)

    # Plot loss
    ax1.plot(epochs, train_history['loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, test_history['loss'], 'r-', label='Test Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Test Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot accuracy
    ax2.plot(epochs, train_history['acc'], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, test_history['acc'], 'r-', label='Test Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Test Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")

    plt.show()


def plot_confusion_matrix(conf_matrix, class_names=None, save_path=None, normalize=True):
    """
    Plot confusion matrix

    Args:
        conf_matrix: Confusion matrix (numpy array or list)
        class_names: List of class names
        save_path: Path to save the plot
        normalize: Whether to normalize the confusion matrix
    """
    conf_matrix = np.array(conf_matrix)

    if normalize:
        conf_matrix = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))

    # If too many classes, don't show all labels
    if len(conf_matrix) > 20:
        sns.heatmap(conf_matrix, cmap='Blues', square=True, cbar_kws={'label': 'Frequency'})
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
    else:
        sns.heatmap(conf_matrix, annot=True, fmt='.2f' if normalize else 'd',
                   cmap='Blues', square=True, xticklabels=class_names,
                   yticklabels=class_names, cbar_kws={'label': 'Frequency'})
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

    title = 'Normalized Confusion Matrix' if normalize else 'Confusion Matrix'
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.show()


def plot_experiments_comparison(results_path, save_path=None):
    """
    Compare results from multiple experiments

    Args:
        results_path: Path to JSON file with all experiment results
        save_path: Path to save the plot
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    # Extract experiment names and accuracies
    exp_names = []
    accuracies = []

    for name, result in results.items():
        if 'best_accuracy' in result:
            exp_names.append(name)
            accuracies.append(result['best_accuracy'])

    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.viridis(np.linspace(0, 1, len(exp_names)))
    bars = ax.bar(range(len(exp_names)), accuracies, color=colors, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
               f'{acc:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xlabel('Experiment', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Comparison of Different Approaches', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(exp_names)))
    ax.set_xticklabels(exp_names, rotation=45, ha='right')
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim([0, 100])

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")

    plt.show()


def visualize_predictions(model, test_loader, device, idx_to_class, num_samples=16, save_path=None):
    """
    Visualize model predictions on sample images

    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to run on
        idx_to_class: Mapping from indices to class names
        num_samples: Number of samples to visualize
        save_path: Path to save the plot
    """
    model.eval()

    images_list = []
    labels_list = []
    preds_list = []
    probs_list = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            images_list.extend(inputs.cpu())
            labels_list.extend(labels.cpu())
            preds_list.extend(predicted.cpu())
            probs_list.extend(probs.cpu())

            if len(images_list) >= num_samples:
                break

    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5))
    axes = axes.flatten() if num_samples > 1 else [axes]

    for idx in range(min(num_samples, len(images_list))):
        img = images_list[idx] * std + mean
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)

        true_label = idx_to_class[labels_list[idx].item()]
        pred_label = idx_to_class[preds_list[idx].item()]
        confidence = probs_list[idx].max().item() * 100

        axes[idx].imshow(img)
        axes[idx].axis('off')

        color = 'green' if labels_list[idx] == preds_list[idx] else 'red'
        title = f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%'
        axes[idx].set_title(title, fontsize=9, color=color, fontweight='bold')

    # Hide empty subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Model Predictions', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions visualization saved to {save_path}")

    plt.show()


def plot_class_performance(classification_report, top_n=10, save_path=None):
    """
    Plot per-class performance (F1-score)

    Args:
        classification_report: Classification report dictionary
        top_n: Number of best/worst classes to show
        save_path: Path to save the plot
    """
    # Extract per-class metrics
    class_metrics = []
    for class_name, metrics in classification_report.items():
        if isinstance(metrics, dict) and 'f1-score' in metrics:
            class_metrics.append({
                'class': class_name,
                'f1-score': metrics['f1-score'],
                'precision': metrics['precision'],
                'recall': metrics['recall']
            })

    # Sort by F1-score
    class_metrics.sort(key=lambda x: x['f1-score'])

    # Get top and bottom performers
    worst = class_metrics[:top_n]
    best = class_metrics[-top_n:][::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot worst performers
    classes = [m['class'] for m in worst]
    f1_scores = [m['f1-score'] * 100 for m in worst]

    ax1.barh(range(len(classes)), f1_scores, color='salmon', edgecolor='black')
    ax1.set_yticks(range(len(classes)))
    ax1.set_yticklabels(classes)
    ax1.set_xlabel('F1-Score (%)', fontsize=12)
    ax1.set_title(f'Top {top_n} Worst Performing Classes', fontsize=13, fontweight='bold')
    ax1.grid(True, axis='x', alpha=0.3)

    # Plot best performers
    classes = [m['class'] for m in best]
    f1_scores = [m['f1-score'] * 100 for m in best]

    ax2.barh(range(len(classes)), f1_scores, color='lightgreen', edgecolor='black')
    ax2.set_yticks(range(len(classes)))
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('F1-Score (%)', fontsize=12)
    ax2.set_title(f'Top {top_n} Best Performing Classes', fontsize=13, fontweight='bold')
    ax2.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class performance plot saved to {save_path}")

    plt.show()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='可视化工具 - 用于生成训练结果的各种图表')
    parser.add_argument('--function', type=str, required=True,
                        choices=['training', 'confusion', 'comparison', 'predictions', 'class_perf', 'all'],
                        help='''选择要使用的可视化功能:
                        training - 绘制训练曲线
                        confusion - 绘制混淆矩阵
                        comparison - 比较不同实验
                        predictions - 可视化模型预测
                        class_perf - 绘制类别性能
                        all - 生成所有可视化''')

    # 通用参数
    parser.add_argument('--save_dir', type=str, default='results/plots',
                        help='保存图片的目录')

    # 训练曲线参数
    parser.add_argument('--results_file', type=str, default='results/all_experiments.json',
                        help='实验结果JSON文件路径')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='指定要可视化的实验名称')

    # 混淆矩阵参数
    parser.add_argument('--eval_file', type=str, default='results/evaluation_results.json',
                        help='评估结果JSON文件路径')
    parser.add_argument('--normalize', action='store_true', default=True,
                        help='是否归一化混淆矩阵')

    # 预测可视化参数
    parser.add_argument('--model_name', type=str, default='resnet50',
                        help='模型名称')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/resnet50_best.pth',
                        help='模型checkpoint路径')
    parser.add_argument('--data_dir', type=str, default='data/dataset',
                        help='数据集目录')
    parser.add_argument('--num_samples', type=int, default=16,
                        help='预测可视化显示的样本数量')

    args = parser.parse_args()

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 根据选择的功能执行相应的可视化
    if args.function == 'training' or args.function == 'all':
        print("\n" + "=" * 80)
        print("绘制训练曲线")
        print("=" * 80)
        try:
            with open(args.results_file, 'r') as f:
                results = json.load(f)

            # 如果指定了实验名称，只绘制该实验
            if args.exp_name:
                if args.exp_name in results and 'train_history' in results[args.exp_name]:
                    exp_result = results[args.exp_name]
                    plot_training_history(
                        train_history=exp_result['train_history'],
                        test_history=exp_result['test_history'],
                        save_path=os.path.join(args.save_dir, f'{args.exp_name}_training.png')
                    )
                else:
                    print(f"⚠️  未找到实验: {args.exp_name}")
            else:
                # 绘制所有实验的训练曲线
                for exp_name, exp_result in results.items():
                    if 'train_history' in exp_result and 'test_history' in exp_result:
                        print(f"\n绘制 {exp_name} 的训练曲线...")
                        plot_training_history(
                            train_history=exp_result['train_history'],
                            test_history=exp_result['test_history'],
                            save_path=os.path.join(args.save_dir, f'{exp_name.replace(" ", "_")}_training.png')
                        )
        except FileNotFoundError:
            print(f"❌ 未找到文件: {args.results_file}")
            print("   请先运行训练: python run_experiments.py --mode quick")
        except Exception as e:
            print(f"❌ 错误: {e}")

    if args.function == 'confusion' or args.function == 'all':
        print("\n" + "=" * 80)
        print("绘制混淆矩阵")
        print("=" * 80)
        try:
            with open(args.eval_file, 'r') as f:
                eval_results = json.load(f)

            conf_matrix = eval_results['confusion_matrix']

            # 尝试加载类别名称
            try:
                with open('data/cat_to_name.json', 'r') as f:
                    cat_to_name = json.load(f)
                class_names = [cat_to_name[str(i+1)] for i in range(len(conf_matrix))]
            except:
                class_names = None

            # 绘制归一化混淆矩阵
            plot_confusion_matrix(
                conf_matrix=conf_matrix,
                class_names=class_names,
                save_path=os.path.join(args.save_dir, 'confusion_matrix_normalized.png'),
                normalize=True
            )

            # 绘制原始混淆矩阵
            plot_confusion_matrix(
                conf_matrix=conf_matrix,
                class_names=class_names,
                save_path=os.path.join(args.save_dir, 'confusion_matrix_raw.png'),
                normalize=False
            )
        except FileNotFoundError:
            print(f"❌ 未找到文件: {args.eval_file}")
            print("   请先运行评估: python evaluate.py")
        except Exception as e:
            print(f"❌ 错误: {e}")

    if args.function == 'comparison' or args.function == 'all':
        print("\n" + "=" * 80)
        print("比较不同实验结果")
        print("=" * 80)
        try:
            plot_experiments_comparison(
                results_path=args.results_file,
                save_path=os.path.join(args.save_dir, 'experiments_comparison.png')
            )
        except FileNotFoundError:
            print(f"❌ 未找到文件: {args.results_file}")
            print("   请先运行完整实验: python run_experiments.py --mode full")
        except Exception as e:
            print(f"❌ 错误: {e}")

    if args.function == 'predictions' or args.function == 'all':
        print("\n" + "=" * 80)
        print("可视化模型预测")
        print("=" * 80)
        try:
            from dataset import create_dataloaders
            from models import create_model
            from utils import load_checkpoint

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {device}")

            # 加载数据
            print("加载测试数据...")
            _, test_loader, num_classes, idx_to_class = create_dataloaders(
                data_dir=args.data_dir,
                batch_size=32,
                img_size=224,
                num_workers=4,
                use_albumentations=False
            )

            # 加载模型
            print(f"加载模型: {args.model_name}")
            model = create_model(
                model_name=args.model_name,
                num_classes=num_classes,
                pretrained=False
            )

            # 加载checkpoint
            print(f"加载checkpoint: {args.checkpoint}")
            model, _, _, _ = load_checkpoint(model, None, args.checkpoint)
            model = model.to(device)

            # 可视化预测
            visualize_predictions(
                model=model,
                test_loader=test_loader,
                device=device,
                idx_to_class=idx_to_class,
                num_samples=args.num_samples,
                save_path=os.path.join(args.save_dir, 'predictions_visualization.png')
            )
        except FileNotFoundError as e:
            print(f"❌ 文件未找到: {e}")
            print("   请确保已训练模型并保存了checkpoint")
        except Exception as e:
            print(f"❌ 错误: {e}")

    if args.function == 'class_perf' or args.function == 'all':
        print("\n" + "=" * 80)
        print("绘制类别性能")
        print("=" * 80)
        try:
            with open(args.eval_file, 'r') as f:
                eval_results = json.load(f)

            classification_report = eval_results['classification_report']

            plot_class_performance(
                classification_report=classification_report,
                top_n=10,
                save_path=os.path.join(args.save_dir, 'class_performance.png')
            )
        except FileNotFoundError:
            print(f"❌ 未找到文件: {args.eval_file}")
            print("   请先运行评估: python evaluate.py")
        except Exception as e:
            print(f"❌ 错误: {e}")

    print("\n" + "=" * 80)
    print("✓ 可视化完成！")
    print(f"  查看结果: {args.save_dir}/")
    print("=" * 80)
