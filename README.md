# Neural Network Approximation: PINNs vs ReLU Models

This repository contains the implementation, experiments, and report for our project on **Neural Network Approximation** with a focus on **1D and 2D function approximation**. We explore and compare two deep learning approaches:  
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
The main goal of this project is to investigate the ability of neural networks to approximate **1D & 2D mathematical functions** f:[0,1]→R and f:[0,1]2→Rf : [0,1]^2 \rightarrow \mathbb{R}f:[0,1]2→R using . Specifically, we:  
- evaluate **ReLU-based models** as universal function approximators.  
- develop **PINNs** that incorporate ODE constraints into the training process.  
- compare their performances and computational trade-offs.  

---

## Methodology
We implemented and compared two models:  

- **PINNs**: Physics-Informed Neural Networks that incorporate ODE residuals into the loss function.  
- **ReLU Networks**: Classical feedforward MLPs with ReLU activations, leveraging their universal approximation property.  

Each model was tested on **1D and 2D functions**.  


## Installation  
Python 3.9+          
PyTorch            
NumPy, Matplotlib, SciPy            
Jupyter Notebook    

---
## Results and Discussion

PINNs: High accuracy with small datasets; strong at enforcing PDE constraints but computationally demanding.                 
ReLU Networks: Efficient and flexible, strong in data-rich settings, but struggle with enforcing physics without explicit constraints.      
Both models confirmed the universal approximation theorem in practice but exhibited trade-offs in scalability, interpretability, and generalization.

---
##  Ideas for Improvement
Explore hybrid PINN-ReLU models to combine efficiency and physics-awareness.                                                      
Extend to integro-differential and fractional-order PDEs.   
Optimize training with adaptive loss weighting and spectral bias reduction techniques.   
Investigate transfer learning for PINNs to reduce computation time across similar PDEs.  

---
##  References

[1] Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics.          
[2] Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.                         
[3] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS.                   
[4] Liu, B., & Liang, Y. (2021). Optimal function approximation with ReLU neural networks. Neurocomputing.                                    
[5] Fokina, D., & Oseledets, I. (2023). Growing axons: greedy learning of neural networks with application to function approximation. RNAMM.








