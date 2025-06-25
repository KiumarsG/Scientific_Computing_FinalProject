# 🧠 Neural Network Approximation

### A Scientific Computing Practical Project

---

## 📌 Project Overview

This project demonstrates how **Neural Networks** can approximate mathematical functions using **PyTorch**. It focuses on training a feedforward neural network to learn functions like `f(x) = sin(x)`, `f(x) = x²`, and `f(x) = exp(-x²)` by minimizing the Mean Squared Error loss between predicted and actual values.

---

## 📂 Project Structure

```text
.
├── nna/                    # Core modules
│   ├── data_loader.py      # Generate synthetic data
│   ├── model.py            # Network architecture
│   ├── train.py            # Training routine
│   ├── evaluate.py         # Evaluation of model
│   └── utils.py            # Helper functions
│
├── tests/                 # Unit tests using pytest
│   ├── test_data_loader.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   └── test_utils.py
│
├── requirements.txt       # Dependencies
├── README.md              # Project summary
└── .gitlab-ci.yml         # (Optional) GitLab CI pipeline