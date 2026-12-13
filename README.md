![License](https://img.shields.io/badge/License-MIT-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-red)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![CI](https://github.com/suryansh-1234/NeuralNetworkTraining/actions/workflows/ci.yml/badge.svg)
NeuralNetworkTraining

Independent neural network experiments built with PyTorch.

"CI" (https://github.com/suryansh-1234/NeuralNetworkTraining/actions/workflows/ci.yml/badge.svg)
"Python" (https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
"PyTorch" (https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?logo=pytorch&logoColor=white)
"License" (https://img.shields.io/badge/License-MIT-green)

---

Overview

NeuralNetworkTraining is an independent machine learning project focused on experimenting with neural networks, deep learning concepts, optimization algorithms, and model training using PyTorch.

The project is designed to explore neural network architectures and understand how models learn from data through forward propagation, loss calculation, backpropagation, and optimization.

This repository is independent of QntaLM and other QntaTechnologies projects.

Experiments

Experiment 001: Binary Classification

Status: Completed

A feedforward neural network trained to classify two-dimensional points into two categories based on their distance from the origin.

Classification rule:

[
x^2+y^2 < 0.64
]

- Class 1: Points inside the circle.
- Class 0: Points outside or on the circle.

Model Architecture

Layer| Configuration
Input| 2 neurons
Hidden Layer 1| 16 neurons + ReLU
Hidden Layer 2| 16 neurons + ReLU
Output| 1 neuron

Total trainable parameters: 337

Training Configuration

Parameter| Value
Framework| PyTorch
Training samples| 2,000
Testing samples| 500
Epochs| 100
Batch size| 64
Optimizer| Adam
Learning rate| 0.01
Loss function| BCEWithLogitsLoss
Random seed| 42

Experimental Results

Metric| Result
Test accuracy| 99.00%
Training epochs| 100
Trainable parameters| 337

Results recorded from the initial experiment run. Actual results may vary with changes to the dataset, architecture, or training configuration.

---

Repository Structure

NeuralNetworkTraining/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── neural_network.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore

Generated model checkpoints are excluded from version control.

Installation

Requirements

- Python 3.12 or compatible Python version
- PyTorch 2.11.0 or compatible version
- pip

Install Dependencies

git clone https://github.com/suryansh-1234/NeuralNetworkTraining.git

cd NeuralNetworkTraining

python -m pip install -r requirements.txt

Run Experiment 001

python neural_network.py

The program trains the neural network, evaluates its performance, displays predictions, and saves the trained model as:

experiment_001.pth

Automated Testing and CI

This repository uses GitHub Actions for Continuous Integration.

The CI workflow automatically:

1. Checks out the repository.
2. Sets up Python.
3. Installs project dependencies.
4. Checks Python syntax.
5. Executes Experiment 001.

Workflows run on pushes, pull requests targeting "main", and manual dispatches.

View workflow executions:

"GitHub Actions" (https://github.com/suryansh-1234/NeuralNetworkTraining/actions)

Technologies

- Python
- PyTorch
- Deep Learning
- Artificial Neural Networks
- Binary Classification
- Git
- GitHub Actions

Development Roadmap

- [x] Initial neural network implementation
- [x] Synthetic dataset generation
- [x] Forward propagation
- [x] Backpropagation
- [x] Model optimization
- [x] Model evaluation
- [x] Model checkpoint saving
- [x] Initial GitHub release
- [x] Continuous Integration workflow
- [ ] Automated unit testing with pytest
- [ ] Neural network decision-boundary visualization
- [ ] Experiment tracking
- [ ] Additional neural network architectures
- [ ] Further optimization experiments

Contributing

Contributions, suggestions, and improvements are welcome.

For substantial changes, open an issue to discuss the proposed improvement before submitting a pull request.

License

This project is licensed under the MIT License. See "LICENSE" (LICENSE) for details.

---

Maintained by Suryansh Singh Bhadouriya

Independent machine learning experiments.
