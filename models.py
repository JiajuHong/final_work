"""
Model architectures for fine-grained image classification
"""
import torch
import torch.nn as nn
import timm
from torchvision import models


class ResNetBaseline(nn.Module):
    """ResNet-50 baseline model with pretrained ImageNet weights"""

    def __init__(self, num_classes, pretrained=True):
        super(ResNetBaseline, self).__init__()
        self.model = models.resnet50(pretrained=pretrained)

        # Replace the final fully connected layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class ResNetWithAttention(nn.Module):
    """ResNet-50 with CBAM attention mechanism"""

    def __init__(self, num_classes, pretrained=True):
        super(ResNetWithAttention, self).__init__()

        # Load pretrained ResNet
        self.backbone = models.resnet50(pretrained=pretrained)

        # Remove the final FC layer
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])

        # Add CBAM attention
        self.cbam = CBAM(2048)

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final classifier
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""

    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class ChannelAttention(nn.Module):
    """Channel Attention Module"""

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()

        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))

        out = avg_out + max_out
        return self.sigmoid(out).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """Spatial Attention Module"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class VisionTransformer(nn.Module):
    """Vision Transformer model using timm library"""

    def __init__(self, num_classes, model_name='vit_base_patch16_224', pretrained=True):
        super(VisionTransformer, self).__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.model(x)


def create_model(model_name, num_classes, pretrained=True):
    """
    Factory function to create models

    Args:
        model_name: Name of the model ('resnet50', 'resnet_cbam', 'vit', etc.)
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights

    Returns:
        model: PyTorch model
    """
    if model_name == 'resnet50':
        return ResNetBaseline(num_classes, pretrained)
    elif model_name == 'resnet_cbam':
        return ResNetWithAttention(num_classes, pretrained)
    elif model_name.startswith('vit'):
        return VisionTransformer(num_classes, model_name, pretrained)
    elif model_name == 'resnet50_focal':
        return ResNetBaseline(num_classes, pretrained)
    elif model_name == 'resnet50_albu':
        return ResNetBaseline(num_classes, pretrained)
    else:
        raise ValueError(f"Unknown model: {model_name}")

