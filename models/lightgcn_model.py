#!/usr/bin/env python3
"""
LightGCN: Simplified and Efficient Graph Convolution Network for Recommendation
===============================================================================
Paper: He et al., "LightGCN: Simplifying and Powering Graph Convolution Network
       for Recommendation" (SIGIR 2020)

Key Innovation: Removes feature transformation and nonlinear activation from GCN
- Only retains neighbor aggregation (the most essential component)
- Learns user/item embeddings via multi-layer graph convolution
- Achieves better performance with fewer parameters than NGCF
"""

import numpy as np
from scipy.sparse import csr_matrix

class LightGCNModel:
    def __init__(self, n_users, n_items, latent_dim=32, n_layers=3):
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        self.user_emb = np.random.normal(0, 0.01, (n_users, latent_dim))
        self.item_emb = np.random.normal(0, 0.01, (n_items, latent_dim))

    def graph_convolution(self, train_matrix):
        """Aggregate neighbor embeddings via normalized adjacency"""
        user_degree = np.array(train_matrix.sum(axis=1)).flatten()
        item_degree = np.array(train_matrix.sum(axis=0)).flatten()
        user_degree[user_degree == 0] = 1
        item_degree[item_degree == 0] = 1

        all_user_embs = [self.user_emb]
        all_item_embs = [self.item_emb]

        for layer in range(self.n_layers):
            norm_matrix = train_matrix.multiply(
                1.0 / np.sqrt(user_degree[:, None] * item_degree[None, :])
            )
            new_user_emb = norm_matrix @ all_item_embs[-1]
            new_item_emb = norm_matrix.T @ all_user_embs[-1]
            all_user_embs.append(new_user_emb)
            all_item_embs.append(new_item_emb)

        final_user = np.mean(all_user_embs, axis=0)
        final_item = np.mean(all_item_embs, axis=0)
        return final_user, final_item

    def predict(self, user_idx, item_idx, final_user, final_item):
        score = np.dot(final_user[user_idx], final_item[item_idx])
        return max(1, min(5, 3.5 + score))

    def bpr_loss(self, user_idx, pos_item_idx, neg_item_idx, final_user, final_item):
        pos_score = np.dot(final_user[user_idx], final_item[pos_item_idx])
        neg_score = np.dot(final_user[user_idx], final_item[neg_item_idx])
        return -np.log(1 / (1 + np.exp(-(pos_score - neg_score))))
