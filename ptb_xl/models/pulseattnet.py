import torch
from torch import nn
from torch.nn import functional as F


class TemporalAttention(nn.Module):
    """时序注意力机制"""
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, lstm_output):
        attention_weights = self.attention(lstm_output)
        attention_weights = F.softmax(attention_weights, dim=1)
        context_vector = torch.sum(lstm_output * attention_weights, dim=1)
        return context_vector, attention_weights

class CNN_LSTM_WithAttention(nn.Module):
    def __init__(self, input_channels=12, num_classes=5, input_size=5000, dropout_rate=0.4):
        super(CNN_LSTM_WithAttention, self).__init__()
        self.num_classes = num_classes

        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=input_channels, out_channels=32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.AdaptiveAvgPool1d(50)  # 自适应池化到固定长度
        )

        # LSTM层
        self.lstm = nn.LSTM(input_size=128, hidden_size=256, num_layers=1,
                           batch_first=True, bidirectional=False, dropout=0.0)

        # 时序注意力机制
        self.temporal_attention = TemporalAttention(256)  # 

        # 分类器 - 增加Dropout防止过拟合
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # CNN特征提取
        conv_features = self.conv_layers(x)
        conv_features = conv_features.permute(0, 2, 1)

        # LSTM时序建模
        lstm_out, _ = self.lstm(conv_features)

        # 应用时序注意力
        attention_output, attention_weights = self.temporal_attention(lstm_out)

        # 分类
        output = self.classifier(attention_output)

        return attention_output, output, attention_weights


PulseAttNet = CNN_LSTM_WithAttention
