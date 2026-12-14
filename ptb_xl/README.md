PTB-XL ECG Classification

Overview

This project implements PulseAttNet, a CNN-LSTM architecture with temporal attention, for 12-lead ECG classification.

Classification Tasks

* Five-class classification: NORM, MI, CD, HYP, and STTC.
* Binary classification: normal ECG versus myocardial infarction.

The multiclass implementation assigns a single label based on the dominant SCP diagnostic statement.

### Dataset
- Dataset: PTB-XL
- Version: 1.0.1
- Source: [PhysioNet PTB-XL v1.0.1](https://physionet.org/content/ptb-xl/1.0.1/)

The dataset is publicly available on PhysioNet. Users should download the dataset separately.

Data Processing

* Sampling frequency: 500 Hz
* Signal duration: 10 seconds
* Input shape: (12, 5000)
* Third-order Butterworth bandpass filtering: 0.5–100 Hz
* Lead-wise Z-score normalization
* Gaussian noise and random amplitude scaling for training augmentation
* Patient-level train/validation/test split: 60%/20%/20%

PulseAttNet Architecture

* Conv1D channels: 32, 64, 128
* Convolution kernel sizes: 5, 3, 3
* Batch normalization and ReLU
* Max pooling and adaptive average pooling
* Single-layer unidirectional LSTM with 256 hidden units
* Temporal attention with learned weights
* Fully connected classifier: 256 → 128 → 64 → output classes
* Classifier dropout rates: 0.4 and 0.2

Training Configuration

Parameter	Value
Optimizer	Adam
Learning rate	0.0001
Loss function	CrossEntropyLoss
Batch size	32
Maximum epochs	200
Early stopping patience	15
Random seed	42

Experimental Variants

* Standard PulseAttNet for five-class classification
* PulseAttNet for binary MI classification
* Exploratory Focal Loss variant with a deeper bidirectional LSTM and wider convolutional layers

Project Status

Original doctoral research implementations are under review and refactoring.

Historical results have not yet been independently reproduced in this repository.

Future Work

* Modularize model and training code.
* Verify evaluation metrics and dataset splits.
* Conduct multi-seed experiments.
* Implement a Transformer baseline.
* Compare model performance and computational complexity.
