"""
Evaluation script for fine-grained image classification
"""
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, top_k_accuracy_score
import numpy as np
from tqdm import tqdm
import json

from dataset import create_dataloaders
from models import create_model
from utils import load_checkpoint


def evaluate_model(model, test_loader, device, idx_to_class=None):
    """
    Comprehensive evaluation of the model

    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: Device to run on
        idx_to_class: Mapping from class indices to class names

    Returns:
        Dictionary containing evaluation metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    print("Evaluating model...")
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)

    # Top-5 accuracy
    top5_acc = top_k_accuracy_score(all_labels, all_probs, k=min(5, all_probs.shape[1]))

    # Classification report
    target_names = None
    if idx_to_class is not None:
        target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    report = classification_report(
        all_labels,
        all_preds,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)

    results = {
        'accuracy': accuracy,
        'top5_accuracy': top5_acc,
        'classification_report': report,
        'confusion_matrix': conf_matrix.tolist(),
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist(),
        'probabilities': all_probs.tolist()
    }

    # Print results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"Top-5 Accuracy: {top5_acc * 100:.2f}%")
    print(f"\nPer-class metrics:")
    print(classification_report(all_labels, all_preds, target_names=target_names, zero_division=0))

    return results


def evaluate_checkpoint(config):
    """
    Load a checkpoint and evaluate it

    Args:
        config: Dictionary containing evaluation configuration
    """
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    print("\nLoading datasets...")
    _, test_loader, num_classes, idx_to_class = create_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config.get('batch_size', 32),
        img_size=config.get('img_size', 224),
        num_workers=config.get('num_workers', 4),
        use_albumentations=config.get('use_albumentations', False)
    )

    print(f"Number of classes: {num_classes}")

    # Create model
    print(f"\nCreating model: {config['model_name']}")
    model = create_model(
        model_name=config['model_name'],
        num_classes=num_classes,
        pretrained=False  # We'll load weights from checkpoint
    )

    # Load checkpoint
    print(f"\nLoading checkpoint: {config['checkpoint_path']}")
    model, _, _, _ = load_checkpoint(model, None, config['checkpoint_path'])
    model = model.to(device)

    # Evaluate
    results = evaluate_model(model, test_loader, device, idx_to_class)

    # Save results
    if config.get('save_results', True):
        save_path = config.get('results_path', 'results/evaluation_results.json')
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        results_to_save = {
            'accuracy': results['accuracy'],
            'top5_accuracy': results['top5_accuracy'],
            'classification_report': results['classification_report'],
            'confusion_matrix': results['confusion_matrix']
        }

        with open(save_path, 'w') as f:
            json.dump(results_to_save, f, indent=4)
        print(f"\nResults saved to {save_path}")

    return results


if __name__ == '__main__':
    # Example evaluation configuration
    config = {
        'data_dir': 'data/dataset',
        'model_name': 'resnet50',
        'checkpoint_path': 'checkpoints/resnet50_best.pth',
        'batch_size': 32,
        'img_size': 224,
        'num_workers': 4,
        'use_albumentations': False,
        'save_results': True,
        'results_path': 'results/evaluation_results.json'
    }
    # config = {
    #     'data_dir': 'data/dataset',
    #     'model_name': 'resnet_cbam',
    #     'checkpoint_path': 'checkpoints/resnet_cbam_best.pth',
    #     'batch_size': 32,
    #     'img_size': 224,
    #     'num_workers': 4,
    #     'use_albumentations': False,
    #     'save_results': True,
    #     'results_path': 'results/evaluation_results_cbam.json'
    # }
    #
    # config = {
    #     'data_dir': 'data/dataset',
    #     'model_name': 'vit_base_patch16_224',
    #     'checkpoint_path': 'checkpoints/vit_base_patch16_224_best.pth',
    #     'batch_size': 32,
    #     'img_size': 224,
    #     'num_workers': 4,
    #     'use_albumentations': False,
    #     'save_results': True,
    #     'results_path': 'results/evaluation_results_vit.json'
    # }
    # config = {
    #     'data_dir': 'data/dataset',
    #     'model_name': 'resnet50_focal',
    #     'checkpoint_path': 'checkpoints/resnet50_focal_best.pth',
    #     'batch_size': 32,
    #     'img_size': 224,
    #     'num_workers': 4,
    #     'use_albumentations': False,
    #     'save_results': True,
    #     'results_path': 'results/evaluation_results_focal.json'
    # }
    # config = {
    #     'data_dir': 'data/dataset',
    #     'model_name': 'resnet50_albu',
    #     'checkpoint_path': 'checkpoints/resnet50_albu_best.pth',
    #     'batch_size': 32,
    #     'img_size': 224,
    #     'num_workers': 4,
    #     'use_albumentations': True,
    #     'save_results': True,
    #     'results_path': 'results/evaluation_results_albu.json'
    # }

    results = evaluate_checkpoint(config)

