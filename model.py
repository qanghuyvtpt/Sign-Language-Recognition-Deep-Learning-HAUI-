"""CNN-LSTM model for sign-language video classification."""

import torch
import torch.nn as nn
from torchvision import models


class CNNLSTM(nn.Module):
    """EfficientNet-B0 frame encoder followed by an LSTM classifier."""

    def __init__(
        self,
        num_classes,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
        pretrained=True,
    ):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.cnn = models.efficientnet_b0(weights=weights)

        old_conv = self.cnn.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        self.cnn.features[0][0] = new_conv
        self.cnn.classifier = nn.Identity()
        self.feature_dim = 1280

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: [batch, time, channels, height, width]
        batch_size, time_steps, channels, height, width = x.shape
        x = x.reshape(batch_size * time_steps, channels, height, width)
        features = self.cnn(x)
        features = features.reshape(batch_size, time_steps, self.feature_dim)
        lstm_out, _ = self.lstm(features)
        return self.fc(self.dropout(lstm_out[:, -1, :]))
