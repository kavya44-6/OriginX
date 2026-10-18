import torch
import torch.nn as nn
import torch.nn.functional as F

class OriginXCNN(nn.Module):
    """
    Custom Convolutional Neural Network built from scratch for OriginX image classification.
    
    CRITICAL SPECIFICATION:
    - Trained strictly from scratch with random weight initialization (Kaiming Normal).
    - No pretrained weights, no transfer learning, no standard model backbones.
    - 3 classes: 0 = fake (AI-generated), 1 = manipulated, 2 = real.
    """
    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        super(OriginXCNN, self).__init__()
        self.num_classes = num_classes

        # Feature extractor with 4 convolutional blocks
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 224x224 -> 112x112
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 112x112 -> 56x56
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 56x56 -> 28x28
        )

        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 28x28 -> 14x14
        )

        # Global adaptive pooling to accommodate flexible input spatial sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully connected classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes)
        )

        # Initialize weights randomly from scratch
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Explicit random weight initialization (Kaiming Normal / He initialization).
        Ensures NO pretrained weights or pre-trained representations are used.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def get_target_layer_for_gradcam(self) -> nn.Module:
        """
        Returns the last convolutional layer used for Grad-CAM activation mapping.
        """
        return self.conv_block4[0]  # The Conv2d layer in conv_block4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        return x

def build_model(num_classes: int = 3) -> OriginXCNN:
    """
    Factory function for instantiating OriginXCNN model starting from random weights.
    """
    model = OriginXCNN(num_classes=num_classes)
    return model
