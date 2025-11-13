"""
Training script for fine-grained image classification
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import os

from dataset import create_dataloaders
from models import create_model
from utils import set_seed, save_checkpoint, get_lr, FocalLoss, save_results


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': running_loss / (pbar.n + 1),
            'acc': 100. * correct / total
        })

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device, epoch=None):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    desc = f'Epoch {epoch} [Val]' if epoch is not None else 'Validation'
    pbar = tqdm(val_loader, desc=desc)

    with torch.no_grad():
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def train_model(config):
    """
    Main training function

    Args:
        config: Dictionary containing training configuration
    """
    # Set random seed
    set_seed(config.get('seed', 42))

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    print("\nLoading datasets...")
    train_loader, test_loader, num_classes, idx_to_class = create_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        img_size=config['img_size'],
        num_workers=config.get('num_workers', 4),
        use_albumentations=config.get('use_albumentations', False)
    )

    print(f"Number of classes: {num_classes}")

    # Create model
    print(f"\nCreating model: {config['model_name']}")
    model = create_model(
        model_name=config['model_name'],
        num_classes=num_classes,
        pretrained=config.get('pretrained', True)
    )
    model = model.to(device)

    # Loss function
    if config.get('use_focal_loss', False):
        criterion = FocalLoss(
            alpha=config.get('focal_alpha', 1),
            gamma=config.get('focal_gamma', 2)
        )
        print("Using Focal Loss")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using Cross Entropy Loss")

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config.get('weight_decay', 0.01)
    )

    # Learning rate scheduler
    if config.get('scheduler', 'cosine') == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['epochs'],
            eta_min=config.get('min_lr', 1e-6)
        )
    else:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.1,
            patience=5,
            verbose=True
        )

    # Training loop
    best_acc = 0.0
    train_history = {'loss': [], 'acc': []}
    test_history = {'loss': [], 'acc': []}

    print(f"\nStarting training for {config['epochs']} epochs...")
    print("=" * 80)

    for epoch in range(1, config['epochs'] + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        train_history['loss'].append(train_loss)
        train_history['acc'].append(train_acc)

        # Validate (using test set since we don't have a separate validation set)
        test_loss, test_acc = validate(
            model, test_loader, criterion, device, epoch
        )
        test_history['loss'].append(test_loss)
        test_history['acc'].append(test_acc)

        # Update learning rate
        if config.get('scheduler', 'cosine') == 'cosine':
            scheduler.step()
        else:
            scheduler.step(test_acc)

        # Print epoch summary
        print(f"\nEpoch {epoch}/{config['epochs']} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        print(f"  Learning Rate: {get_lr(optimizer):.6f}")

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(
                config.get('save_dir', 'checkpoints'),
                f"{config['model_name']}_best.pth"
            )
            save_checkpoint(model, optimizer, epoch, best_acc, save_path)
            print(f"  ✓ New best model saved! (Acc: {best_acc:.2f}%)")

        print("=" * 80)

    print(f"\nTraining completed!")
    print(f"Best Test Accuracy: {best_acc:.2f}%")

    return {
        'best_acc': best_acc,
        'train_history': train_history,
        'test_history': test_history,
        'num_classes': num_classes,
        'idx_to_class': idx_to_class
    }


if __name__ == '__main__':
    # Example training configuration
    config = {
        'data_dir': 'data/dataset',
        'model_name': 'resnet50',  # Options: 'resnet50', 'resnet_cbam', 'vit_base_patch16_224'
        'batch_size': 32,
        'img_size': 224,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'epochs': 3,
        'num_workers': 4,
        'seed': 42,
        'save_dir': 'checkpoints',
        'use_focal_loss': False,
        'use_albumentations': False,
        'scheduler': 'cosine'
    }

    results = train_model(config)

    os.makedirs('results', exist_ok=True)
    save_results(
        {config['model_name']: results},
        'results/training_results.json'
    )

