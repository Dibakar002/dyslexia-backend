"""
Neural network models for dyslexia detection.

This module contains the CRNN and classifier models used for
handwriting analysis and dyslexia detection.
"""

import torch
import torch.nn as nn


class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network for handwriting recognition.
    
    This model combines CNN layers for feature extraction with GRU layers
    for sequence modeling, making it suitable for handwriting analysis.
    """
    
    def __init__(self, num_classes, rnn_hidden_size=256):
        super(CRNN, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(kernel_size=(2,2), stride=(2,1), padding=(0,1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.ReLU(True), nn.BatchNorm2d(512),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=(2,2), stride=(2,1), padding=(0,1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(True)
        )

        self.map_to_sequence = nn.Linear(512 * 3, rnn_hidden_size)
        self.gru1 = nn.GRU(rnn_hidden_size, rnn_hidden_size, bidirectional=True)
        self.gru2 = nn.GRU(rnn_hidden_size * 2, rnn_hidden_size, bidirectional=True)
        self.output = nn.Linear(rnn_hidden_size * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(2, 0, 1)
        seq = self.map_to_sequence(conv)
        out1, _ = self.gru1(seq)
        out2, _ = self.gru2(out1)
        return self.output(out2)


class CRNNClassifierUnfrozen(nn.Module):
    """
    Dyslexia classifier based on CRNN features.
    
    This model uses a pre-trained CRNN as a feature extractor and adds
    a classification head for dyslexia detection.
    """
    
    def __init__(self, original_crnn, num_classes=1, rnn_hidden_size=256):
        super().__init__()
        self.cnn = original_crnn.cnn
        self.map_to_sequence = original_crnn.map_to_sequence
        self.gru1 = original_crnn.gru1
        self.gru2 = original_crnn.gru2

        self.classification_head = nn.Sequential(
            nn.Linear(rnn_hidden_size * 2, rnn_hidden_size),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(rnn_hidden_size, num_classes)
        )

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(2, 0, 1)
        seq = self.map_to_sequence(conv)
        out1, _ = self.gru1(seq)
        out2, _ = self.gru2(out1)
        features = torch.mean(out2, dim=0)
        return self.classification_head(features)
