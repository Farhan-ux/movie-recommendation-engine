#!/usr/bin/env python3
"""
Neural Collaborative Filtering (NCF) Implementation
====================================================
Paper: He et al., "Neural Collaborative Filtering" (WWW 2017)

Architecture: GMF (Generalized Matrix Factorization) + MLP (Multi-Layer Perceptron)
- GMF path: learns linear interactions via element-wise product
- MLP path: learns non-linear interactions via deep neural network
- NeuCF: combines both paths for hybrid prediction
"""

import numpy as np

class NCFModel:
    def __init__(self, n_users, n_items, latent_dim=32, mlp_layers=[64, 32, 16]):
        self.latent_dim = latent_dim
        self.mlp_layers = mlp_layers
        # GMF embeddings
        self.user_gmf_emb = np.random.normal(0, 0.01, (n_users, latent_dim))
        self.item_gmf_emb = np.random.normal(0, 0.01, (n_items, latent_dim))
        # MLP embeddings (separate from GMF)
        self.user_mlp_emb = np.random.normal(0, 0.01, (n_users, mlp_layers[0] // 2))
        self.item_mlp_emb = np.random.normal(0, 0.01, (n_items, mlp_layers[0] // 2))
        # MLP weights
        self.W1 = np.random.normal(0, 0.01, (mlp_layers[0], mlp_layers[1]))
        self.b1 = np.zeros(mlp_layers[1])
        self.W2 = np.random.normal(0, 0.01, (mlp_layers[1], mlp_layers[2]))
        self.b2 = np.zeros(mlp_layers[2])
        # NeuCF prediction layer
        self.W_pred = np.random.normal(0, 0.01, (latent_dim + mlp_layers[2], 1))
        self.h_gmf = np.ones(latent_dim)

    def forward(self, user_idx, item_idx):
        gmf_output = self.user_gmf_emb[user_idx] * self.item_gmf_emb[item_idx] * self.h_gmf
        mlp_input = np.concatenate([self.user_mlp_emb[user_idx], self.item_mlp_emb[item_idx]])
        hidden1 = np.maximum(0, mlp_input @ self.W1 + self.b1)
        hidden2 = np.maximum(0, hidden1 @ self.W2 + self.b2)
        combined = np.concatenate([gmf_output, hidden2])
        pred = combined @ self.W_pred
        return pred[0]

    def predict(self, user_idx, item_idx):
        raw = self.forward(user_idx, item_idx)
        return max(1, min(5, 3.5 + raw * 2))
