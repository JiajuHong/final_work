import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import os

from dataset import create_dataloaders
from models import create_model
from utils import set_seed, save_checkpoint, get_lr, FocalLoss, save_results


def freeze_backbone(model, model_name):
    """冻结模型的骨干网络，只保留分类头可训练（用于消融实验）
    
    Args:
        model: 模型实例
        model_name: 模型名称，用于确定分类头的名称
    
    Returns:
        trainable_params: 可训练参数列表
    """
    # 首先冻结所有参数
    for param in model.parameters():
        param.requires_grad = False
    
    # 根据模型类型解冻分类头
    if model_name.startswith('vit'):
        # ViT 模型的分类头在 model.model.head
        for param in model.model.head.parameters():
            param.requires_grad = True
        trainable_params = model.model.head.parameters()
        print(f"已冻结 ViT 骨干网络，只训练 head 层")
    elif model_name in ['resnet50', 'resnet50_focal', 'resnet50_albu']:
        # ResNet 模型的分类头在 model.model.fc
        for param in model.model.fc.parameters():
            param.requires_grad = True
        trainable_params = model.model.fc.parameters()
        print(f"已冻结 ResNet 骨干网络，只训练 fc 层")
    elif model_name == 'resnet_cbam':
        # ResNet with CBAM 的分类头在 model.fc
        for param in model.fc.parameters():
            param.requires_grad = True
        trainable_params = model.fc.parameters()
        print(f"已冻结 ResNet+CBAM 骨干网络，只训练 fc 层")
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")
    
    # 统计可训练参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_count:,} ({100*trainable_count/total_params:.2f}%)")
    
    return trainable_params


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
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
    set_seed(config.get('seed', 42))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\nLoading datasets...")
    train_loader, test_loader, num_classes, idx_to_class = create_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        img_size=config['img_size'],
        num_workers=config.get('num_workers', 4),
        use_albumentations=config.get('use_albumentations', False)
    )

    print(f"Number of classes: {num_classes}")

    print(f"\nCreating model: {config['model_name']}")
    model = create_model(
        model_name=config['model_name'],
        num_classes=num_classes,
        pretrained=config.get('pretrained', True)
    )
    model = model.to(device)

    if config.get('use_focal_loss', False):
        criterion = FocalLoss(
            alpha=config.get('focal_alpha', 1),
            gamma=config.get('focal_gamma', 2)
        )
        print("Using Focal Loss")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using Cross Entropy Loss")

    # 消融实验：冻结骨干网络，只训练分类头
    if config.get('freeze_backbone', False):
        print("\n=== 消融实验模式：冻结骨干网络 ===")
        trainable_params = freeze_backbone(model, config['model_name'])
        # 消融实验时使用较大的学习率
        lr = config.get('ablation_lr', 1e-3)
        optimizer = optim.Adam(
            trainable_params,
            lr=lr
        )
        print(f"消融实验学习率: {lr}")
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )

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

