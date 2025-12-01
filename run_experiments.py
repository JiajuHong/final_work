import torch
from train import train_model
from evaluate import evaluate_checkpoint
from utils import save_results, set_seed
import os


def run_all_experiments():

    base_config = {
        'data_dir': 'data/dataset',
        'batch_size': 32,
        'img_size': 224,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'epochs': 5,
        'num_workers': 4,
        'seed': 42,
        'save_dir': 'checkpoints',
        'use_focal_loss': False,
        'use_albumentations': False,
        'scheduler': 'cosine'
    }

    # Experiment configurations
    experiments = [
        # {
        #     'name': 'Baseline: ResNet-50',
        #     'model_name': 'resnet50',
        #     'config': {**base_config}
        # },
        # {
        #     'name': 'ResNet-50 + CBAM Attention',
        #     'model_name': 'resnet_cbam',
        #     'config': {**base_config}
        # },
        # {
        #     'name': 'Vision Transformer (ViT)',
        #     'model_name': 'vit_base_patch16_224',
        #     'config': {**base_config, 'learning_rate': 3e-5}  # ViT typically needs lower LR
        # },
        {
            'name': 'ResNet-50 + Focal Loss',
            'model_name': 'resnet50_focal',
            'config': {**base_config, 'use_focal_loss': True, 'focal_alpha': 1, 'focal_gamma': 2}
        },
        {
            'name': 'ResNet-50 + Albumentations',
            'model_name': 'resnet50_albu',
            'config': {**base_config, 'use_albumentations': True}
        },
        # ViT 消融实验：冻结骨干网络，只训练分类头
        {
            'name': 'ViT Ablation (Freeze Backbone)',
            'model_name': 'vit_base_patch16_224',
            'config': {
                **base_config,
                'freeze_backbone': True,  # 冻结骨干网络
                'ablation_lr': 1e-3,      # 消融实验使用较大学习率
                'epochs': 5               # 5个epoch
            }
        }
    ]

    all_results = {}

    print("\n" + "=" * 80)
    print("RUNNING ALL EXPERIMENTS")
    print("=" * 80)

    for i, exp in enumerate(experiments, 1):
        print(f"\n{'=' * 80}")
        print(f"EXPERIMENT {i}/{len(experiments)}: {exp['name']}")
        print(f"{'=' * 80}\n")

        config = exp['config'].copy()
        config['model_name'] = exp['model_name']

        try:
            # Train model
            results = train_model(config)
            all_results[exp['name']] = {
                'model_name': exp['model_name'],
                'best_accuracy': results['best_acc'],
                'train_history': results['train_history'],
                'test_history': results['test_history']
            }

            print(f"\n✓ {exp['name']} completed successfully!")
            print(f"  Best Test Accuracy: {results['best_acc']:.2f}%")

        except Exception as e:
            print(f"\n✗ {exp['name']} failed with error: {e}")
            all_results[exp['name']] = {'error': str(e)}

    save_results(all_results, 'results/all_experiments2.json')

    print("\n" + "=" * 80)
    print("EXPERIMENTS SUMMARY")
    print("=" * 80)
    print(f"\n{'Experiment':<40} {'Best Accuracy':<15}")
    print("-" * 80)

    for exp_name, result in all_results.items():
        if 'best_accuracy' in result:
            print(f"{exp_name:<40} {result['best_accuracy']:.2f}%")
        else:
            print(f"{exp_name:<40} {'Failed':<15}")

    print("=" * 80)

    return all_results


def run_quick_test():


    print("\n" + "=" * 80)
    print("RUNNING QUICK TEST (5 epochs)")
    print("=" * 80 + "\n")

    config = {
        'data_dir': 'data/dataset',
        'model_name': 'resnet50',
        'batch_size': 32,
        'img_size': 224,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'epochs': 5,  # Just 5 epochs for testing
        'num_workers': 4,
        'seed': 42,
        'save_dir': 'checkpoints',
        'use_focal_loss': False,
        'use_albumentations': False,
        'scheduler': 'cosine'
    }

    results = train_model(config)
    print(f"\n✓ Quick test completed! Best Accuracy: {results['best_acc']:.2f}%")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run experiments')
    parser.add_argument('--mode', type=str, default='quick',
                        choices=['quick', 'full'],
                        help='Run mode: quick (5 epochs) or full (all experiments)')
    args = parser.parse_args()


    set_seed(42)


    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    if args.mode == 'quick':
        run_quick_test()
    else:
        run_all_experiments()

