# Neural Network Approximation: PINNs vs ReLU Models

This repository contains the implementation, experiments, and report for our project on **Neural Network Approximation** with a focus on **2D function approximation**. We explore and compare two powerful deep learning approaches:  
- **ReLU-based Feedforward Networks**
- **Physics-Informed Neural Networks (PINNs)**  

---
  
The project demonstrates how neural networks can approximate 1D and 2D functions, highlighting the trade-offs between data-driven and physics-informed approaches.

---

## Table of Contents
1. [Project Description and Goals](#project-description-and-goals)  
2. [Repository Structure](#repository-structure)  
3. [Methodology](#methodology)  
4. [Installation](#installation)  
5. [Usage](#usage)  
6. [Experiments](#experiments)  
7. [Results and Discussion](#results-and-discussion)  
8. [Ideas for Improvement](#ideas-for-improvement)  
9. [References](#references)  

---
## Project Description and Goals
The main goal of this project is to investigate the ability of neural networks to approximate **1D & 2D mathematical functions**. Specifically, we:  
- evaluate **ReLU-based models** as universal function approximators.  
- develop **PINNs** that incorporate ODE constraints into the training process.  
- compare their performances and computational trade-offs.  

---

## Methodology
We implemented and compared two models:  

- **PINNs**: Physics-Informed Neural Networks that incorporate ODE residuals into the loss function.  
- **ReLU Networks**: Classical feedforward MLPs with ReLU activations, leveraging their universal approximation property.  

Each model was tested on diferent classes of **1D and 2D functions**.  

---

## Installation
Clone this repository and install dependencies:  
```bash
git clone https://gitlab.com/your-username/NN-Approximation.git
cd NN-Approximation
pip install -r requirements.txt
