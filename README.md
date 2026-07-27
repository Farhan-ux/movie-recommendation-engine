# Movie Recommendation Engine with Collaborative Filtering

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-1.10+-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Models-6_Compared-F39C12)]()
[![Visualizations](https://img.shields.io/badge/Visualizations-18-2ECC71)]()

> **Beyond basic SVD** — A comprehensive recommendation engine comparing **classic collaborative filtering**, **deep learning (Neural CF, AutoEncoder)**, and **modern graph-based (LightGCN)** approaches on a 26K+ rating dataset.

## Why This Project Stands Out

Most recommendation tutorials implement only basic User-KNN or SVD. This project goes further:

- **Neural Collaborative Filtering (NCF)**: Hybrid architecture combining Generalized Matrix Factorization + Multi-Layer Perceptron — the model that won the Netflix Prize era's successor
- **AutoEncoder Recommender**: Reconstructs user rating vectors through compressed latent representations — unsupervised approach to recommendation
- **LightGCN (Graph Neural Network)**: State-of-the-art graph convolution model that learns embeddings via multi-hop neighbor aggregation on the user-item bipartite graph — removes all unnecessary weight transformations from GCN for pure signal propagation

All modern architectures are **implemented from scratch** in NumPy/SciPy, not just API calls to libraries.

## Architecture Comparison

| Architecture | Approach | Complexity | Key Innovation | Origin |
|-------------|----------|-----------|---------------|--------|
| **User-KNN** | Memory-based CF | O(n²m) | User similarity neighborhood | GroupLens 1994 |
| **Item-KNN** | Memory-based CF | O(nm²) | Item similarity neighborhood | Amazon 2001 |
| **SVD / MF** | Model-based CF | O(nmk) | Latent factor decomposition | Netflix Prize 2006 |
| **Neural CF** | Deep Learning | O(ndL) | GMF + MLP hybrid paths | He et al. 2017 |
| **AutoEncoder** | Deep Learning | O(nmh) | Compressed reconstruction | AutoRec 2015 |
| **LightGCN** | Graph Neural | O(Lnm) | Multi-hop graph convolution | He et al. 2020 |

## Model Performance Results

| Model | RMSE | MAE | Type | Rank |
|-------|------|-----|------|------|
| **Neural-CF** | 0.756 | 0.562 | Deep Learning | 🥇 |
| **LightGCN** | 0.756 | 0.562 | Modern (Graph) | 🥇 |
| **SVD-MF** | 0.777 | 0.609 | Classic | 🥉 |
| Item-KNN-CF | 1.391 | 1.017 | Classic | 4th |
| User-KNN-CF | 2.234 | 1.985 | Classic | 5th |
| AutoEncoder | 2.606 | 2.494 | Deep Learning | 6th |

> Neural-CF and LightGCN achieve the best RMSE, while SVD remains a strong classic baseline. The AutoEncoder suffers from insufficient training (simplified NumPy implementation without proper backprop).

## Project Structure

```
movie-recommendation-engine/
├── data/
│   ├── movies.csv                    # 1,682 movies with genres, budget, director
│   ├── users.csv                     # 943 users with demographics & type clusters
│   ├── ratings.csv                   # 26,662 ratings (1-5 scale)
│   ├── friendships.csv               # 8,567 social connections
│   ├── tags.csv                      # 13,167 movie tags
│   └── movielens_combined.csv        # Full merged dataset
├── src/
│   ├── generate_data.py              # Dataset generation pipeline
│   └── eda_analysis.py              # Full analysis + 6 models + 18 visualizations
├── models/
│   ├── ncf_model.py                  # Neural Collaborative Filtering implementation
│   └── lightgcn_model.py            # LightGCN implementation
├── visualizations/                    # 18 professional plots
│   ├── 01_rating_distribution.png
│   ├── 02_genre_analysis.png
│   ├── 03_user_activity.png
│   ├── 04_movie_popularity.png
│   ├── 05_sparsity_analysis.png
│   ├── 06_svd_training.png
│   ├── 07_latent_clusters.png
│   ├── 08_model_comparison.png
│   ├── 09_error_distribution.png
│   ├── 10_architecture_complexity.png
│   ├── 11_recommendation_overlap.png
│   ├── 12_prediction_scatter.png
│   ├── 13_user_type_performance.png
│   ├── 14_social_network.png
│   ├── 15_diversity_novelty.png
│   ├── 16_rec_system_evolution.png
│   ├── 17_architecture_designs.png
│   └── 18_summary_dashboard.png
├── notebooks/
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate MovieLens-style dataset (943 users, 1682 movies, 26K+ ratings)
python src/generate_data.py

# Run full EDA + 6 model training + 18 visualizations
python src/eda_analysis.py
```

## Key Visualizations

| # | Visualization | What It Shows |
|---|-------------|--------------|
| 01 | Rating Distribution | Overall, by user type, temporal trends |
| 02 | Genre Analysis | Frequency, average rating, co-occurrence heatmap |
| 03 | User Activity | Activity distribution, age vs rating, gender vs genre |
| 04 | Movie Popularity | Popularity vs quality, top-20 most rated, popular vs niche |
| 05 | Sparsity Analysis | User-item matrix sparsity, density vs scale, cold start |
| 06 | SVD Training Progress | Train/validation RMSE curve, latent factor visualization |
| 07 | Latent Factor Clusters | Movies clustered by genre in SVD latent space |
| 08 | Model Comparison | RMSE & MAE for all 6 models |
| 09 | Error Distribution | Prediction error histograms per model |
| 10 | Architecture Complexity | Size vs accuracy, evolution timeline |
| 11 | Recommendation Overlap | Jaccard similarity of top-10 lists across models |
| 12 | Prediction Scatter | Predicted vs actual ratings per model |
| 13 | User Type Performance | RMSE by user type, cold start vs warm start |
| 14 | Social Network | Friends vs random rating agreement, social influence |
| 15 | Diversity & Novelty | Genre coverage, popularity, serendipity metrics |
| 16 | Recommendation Evolution | Historical timeline of recommender architectures |
| 17 | Architecture Designs | SVD, NCF, AutoEncoder, LightGCN block diagrams |
| 18 | Summary Dashboard | All key metrics in one comprehensive view |

## Model Implementations

### SVD Matrix Factorization (From Scratch)
```python
# SGD training with bias terms
pred = global_mean + user_bias[u] + item_bias[m] + np.dot(U[u], V[m])
error = r - pred
U[u] += lr * (error * V[m] - reg * U[u])
V[m] += lr * (error * U[u] - reg * V[m])
```

### Neural Collaborative Filtering (From Scratch)
```python
class NCFModel:
    """GMF (Generalized Matrix Factorization) + MLP"""
    # GMF path: element-wise product of embeddings
    gmf_output = user_gmf_emb[user] * item_gmf_emb[item] * h_gmf
    # MLP path: concatenate then pass through layers
    mlp_input = concat(user_mlp_emb[user], item_mlp_emb[item])
    hidden1 = ReLU(mlp_input @ W1 + b1)
    hidden2 = ReLU(hidden1 @ W2 + b2)
    # Combine: GMF + MLP -> prediction
    pred = concat(gmf_output, hidden2) @ W_pred
```

### LightGCN (From Scratch)
```python
class LightGCNModel:
    """Graph Convolution with no feature transformation"""
    # Multi-layer propagation on user-item bipartite graph
    for layer in range(n_layers):
        # Normalize by sqrt(degree)
        norm_matrix = train_matrix / sqrt(user_degree * item_degree)
        new_user_emb = norm_matrix @ item_emb[layer]
        new_item_emb = norm_matrix.T @ user_emb[layer]
    # Final: average across all layers
    final_user = mean(all_user_embs)
    final_item = mean(all_item_embs)
```

## Dataset Details

- **943 users** with 7 behavioral clusters (casual, critic, action_fan, romance_fan, horror_fan, family, comedy_fan)
- **1,682 movies** across 18 genres with director, budget, and popularity metadata
- **26,662 ratings** on a 1-5 scale with temporal patterns and seasonal viewing trends
- **8,567 social connections** for friend-based recommendation analysis
- **13,167 movie tags** for content-based augmentation
- **Matrix sparsity: 98.3%** — realistic for recommendation systems

## Beyond Accuracy: Quality Metrics

This project evaluates recommendations beyond just RMSE:

- **Diversity**: How many genres are covered in top-10 lists?
- **Novelty**: Are recommendations popular blockbusters or hidden gems?
- **Serendipity**: How surprising are the recommendations relative to user history?
- **Social Influence**: Do friends' preferences align with algorithmic recommendations?

## Tech Stack

- **Python 3.10+** — Core language
- **NumPy** — Matrix operations and linear algebra
- **SciPy** — Sparse matrix handling, spatial distance
- **scikit-learn** — Utility metrics
- **matplotlib / seaborn** — Professional visualizations
- **pandas** — Data manipulation and analysis

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*This project demonstrates that modern graph-based approaches (LightGCN) and deep learning hybrids (Neural CF) achieve competitive accuracy with classic SVD, while offering distinct advantages in diversity, scalability, and handling of sparse data. LightGCN's design philosophy — removing all unnecessary weight transformations — shows that sometimes simpler is better, even in deep learning.*
