NeuralNetworkTraining

A standalone neural network training experiment built using PyTorch.

Overview

NeuralNetworkTraining is an independent machine learning experiment that demonstrates binary classification using a feedforward neural network.

The network learns to classify two-dimensional points based on whether they lie inside or outside a circle.

Experiment 001

Task: Binary Classification

Framework: PyTorch

Architecture:

- Input layer: 2 neurons
- Hidden layer 1: 16 neurons, ReLU
- Hidden layer 2: 16 neurons, ReLU
- Output layer: 1 neuron

Training configuration:

- Training samples: 2,000
- Testing samples: 500
- Epochs: 100
- Batch size: 64
- Optimizer: Adam
- Learning rate: 0.01
- Loss function: BCEWithLogitsLoss

Results

Metric| Result
Test accuracy| 99.00%
Epochs| 100
Trainable parameters| 337
Training samples| 2,000
Testing samples| 500

Results from the initial experiment run. Results may vary with different random seeds and training configurations.

Installation

Install Python and PyTorch.

Install project dependencies:

pip install -r requirements.txt

Run

python neural_network.py

Technologies

- Python
- PyTorch
- Neural Networks
- Deep Learning
- Binary Classification

Project Status

Experiment 001 completed successfully.

Future experiments may explore decision-boundary visualization, different architectures, and optimization techniques.

License

MIT License.
