# Google AI Model Runtime Prediction
**Kaggle: Google — Fast or Slow? Predict AI Model Runtime** | Graph Neural Network

## Overview
Predicted the runtime of AI computation graphs on Google's XLA compiler
across different tile and layout configurations. Built a custom Graph Neural
Network (GNN) from scratch in PyTorch to learn from the structure of
computational graphs representing real ML models (ResNet, BERT, Inception).

## Approach
- **Graph construction** from XLA computation graphs with 120 node op-codes,
  140 node features, and 18 node config features
- **Adjacency matrix generation** from edge tensors for graph traversal
- **Custom GNN architecture** built using PyTorch and PyTorch Lightning
- **DataLoader pipeline** for batching graph-structured data
- **Evaluation metric:** Kendall's τ (ranking correlation)

## Tech Stack
- PyTorch + PyTorch Lightning (custom GNN layers, training loop)
- Hugging Face Datasets (data pipeline)
- torchmetrics (evaluation)
- numpy, pandas

## Competition
[Kaggle: Google — Fast or Slow? Predict AI Model Runtime](https://www.kaggle.com/competitions/predict-ai-model-runtime)
