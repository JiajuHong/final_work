"""
Dataset module for fine-grained image classification
"""
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class FlowerDataset(Dataset):
    """
    Dataset for fine-grained flower classification
    Assumes directory structure:
    data_dir/
        train/
            class1/
                img1.jpg
                img2.jpg
            class2/
                ...
        test/
            class1/
                ...
    """

    def __init__(self, root_dir, split='train', transform=None, use_albumentations=False):
        """
        Args:
            root_dir: Root directory containing train/ and test/ folders
            split: 'train' or 'test'
            transform: Optional transform to be applied on images
            use_albumentations: Whether to use albumentations library
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.use_albumentations = use_albumentations

        # Build dataset
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        split_dir = os.path.join(root_dir, split)

        # Get all class folders
        classes = sorted([d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d))])

        # Create class mappings
        for idx, class_name in enumerate(classes):
            self.class_to_idx[class_name] = idx
            self.idx_to_class[idx] = class_name

        # Build sample list
        for class_name in classes:
            class_dir = os.path.join(split_dir, class_name)
            class_idx = self.class_to_idx[class_name]

            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))

        print(f"Loaded {len(self.samples)} images from {split} split with {len(classes)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        if self.use_albumentations:
            # Use albumentations
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            if self.transform:
                transformed = self.transform(image=image)
                image = transformed['image']
        else:
            # Use torchvision transforms
            image = Image.open(img_path).convert('RGB')

            if self.transform:
                image = self.transform(image)

        return image, label


def get_transforms(img_size=224, use_albumentations=False):
    """
    Get data transforms for training and testing

    Args:
        img_size: Input image size
        use_albumentations: Whether to use albumentations library

    Returns:
        train_transform, test_transform
    """
    if use_albumentations:
        # Albumentations transforms
        train_transform = A.Compose([
            A.Resize(img_size, img_size),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        test_transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        # Torchvision transforms
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        test_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    return train_transform, test_transform


def create_dataloaders(data_dir, batch_size=32, img_size=224, num_workers=4, use_albumentations=False):
    """
    Create train and test dataloaders

    Args:
        data_dir: Root directory containing train/ and test/ folders
        batch_size: Batch size
        img_size: Input image size
        num_workers: Number of workers for data loading
        use_albumentations: Whether to use albumentations

    Returns:
        train_loader, test_loader, num_classes
    """
    train_transform, test_transform = get_transforms(img_size, use_albumentations)

    train_dataset = FlowerDataset(
        root_dir=data_dir,
        split='train',
        transform=train_transform,
        use_albumentations=use_albumentations
    )

    test_dataset = FlowerDataset(
        root_dir=data_dir,
        split='test',
        transform=test_transform,
        use_albumentations=use_albumentations
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    num_classes = len(train_dataset.class_to_idx)

    return train_loader, test_loader, num_classes, train_dataset.idx_to_class

