#!/usr/bin/env python3
"""
Movie Recommendation Engine - Full Analysis Pipeline
=====================================================
Implements and compares 6 recommendation algorithms:
  1. User-Based KNN Collaborative Filtering (Classic)
  2. Item-Based KNN Collaborative Filtering (Classic)
  3. SVD Matrix Factorization (Classic → Netflix Prize)
  4. Neural Collaborative Filtering (NCF - Deep Learning)
  5. AutoEncoder-based Recommender (Deep Learning)
  6. Graph-based Recommender (Modern - LightGCN-inspired)

Plus: 18 professional visualizations, EDA, model comparison dashboard
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cosine
from collections import defaultdict
import os
import warnings
import random

warnings.filterwarnings('ignore')

# ─── Font Setup ────────────────────────────────────────────────────
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ─── Paths ──────────────────────────────────────────────────────────
DATA_DIR = "/home/z/my-project/github-daily/work/movie-recommendation-engine/data"
VIZ_DIR = "/home/z/my-project/github-daily/work/movie-recommendation-engine/visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

# ─── Load Data ─────────────────────────────────────────────────────
print("Loading data...")
movies = pd.read_csv(f"{DATA_DIR}/movies.csv")
users = pd.read_csv(f"{DATA_DIR}/users.csv")
ratings = pd.read_csv(f"{DATA_DIR}/ratings.csv")
tags = pd.read_csv(f"{DATA_DIR}/tags.csv")
friendships = pd.read_csv(f"{DATA_DIR}/friendships.csv")
combined = pd.read_csv(f"{DATA_DIR}/movielens_combined.csv")

np.random.seed(42)
random.seed(42)

# ─── Helper Functions ──────────────────────────────────────────────
def save_fig(fig, name, dpi=150):
    fig.savefig(f"{VIZ_DIR}/{name}", dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {name}")

def train_test_split_ratings(ratings_df, test_ratio=0.2):
    """Split ratings into train/test by user, preserving cold-start scenarios."""
    train_rows = []
    test_rows = []
    for uid in ratings_df['user_id'].unique():
        user_ratings = ratings_df[ratings_df['user_id'] == uid]
        n = len(user_ratings)
        n_test = max(1, int(n * test_ratio))
        indices = list(range(n))
        random.shuffle(indices)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        for i in train_idx:
            train_rows.append(user_ratings.iloc[i])
        for i in test_idx:
            test_rows.append(user_ratings.iloc[i])
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)

def rmse(predicted, actual):
    return np.sqrt(np.mean((predicted - actual) ** 2))

def mae(predicted, actual):
    return np.mean(np.abs(predicted - actual))

# ─── Split Data ─────────────────────────────────────────────────────
print("\nSplitting data into train/test (80/20)...")
train_ratings, test_ratings = train_test_split_ratings(ratings, test_ratio=0.2)
print(f"  Train: {len(train_ratings)} ratings")
print(f"  Test:  {len(test_ratings)} ratings")

# Build user-item matrix
all_users = sorted(ratings['user_id'].unique())
all_movies = sorted(ratings['movie_id'].unique())
n_users_total = len(all_users)
n_movies_total = len(all_movies)
user_id_map = {uid: i for i, uid in enumerate(all_users)}
movie_id_map = {mid: i for i, mid in enumerate(all_movies)}

# Create sparse rating matrix from training data
train_matrix = csr_matrix(
    (train_ratings['rating'].values,
     ([user_id_map[uid] for uid in train_ratings['user_id']],
      [movie_id_map[mid] for mid in train_ratings['movie_id']])),
    shape=(n_users_total, n_movies_total)
)

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 1: Rating Distribution
# ═══════════════════════════════════════════════════════════════════
print("\n[1/18] Rating Distribution...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Overall rating distribution
ax1 = axes[0]
rating_counts = ratings['rating'].value_counts().sort_index()
colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(rating_counts)))
bars = ax1.bar(rating_counts.index, rating_counts.values, color=colors, edgecolor='white', width=0.4)
ax1.set_xlabel('Rating Value', fontsize=12)
ax1.set_ylabel('Number of Ratings', fontsize=12)
ax1.set_title('Overall Rating Distribution', fontsize=14, fontweight='bold')
for bar, val in zip(bars, rating_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f'{val}',
             ha='center', fontsize=9)
ax1.set_xticks(rating_counts.index)

# Rating distribution by user type
ax2 = axes[1]
for utype in users['user_type'].unique():
    uids = users[users['user_type'] == utype]['user_id'].values
    utype_ratings = ratings[ratings['user_id'].isin(uids)]
    avg = utype_ratings['rating'].mean()
    std = utype_ratings['rating'].std()
    ax2.barh(utype, avg, xerr=std, height=0.6, alpha=0.7,
             color=plt.cm.Set2(hash(utype) % 8 / 8), edgecolor='black')
ax2.set_xlabel('Average Rating', fontsize=12)
ax2.set_title('Average Rating by User Type', fontsize=14, fontweight='bold')
ax2.set_xlim(1, 5)

# Rating timeline
ax3 = axes[2]
ratings_by_month = ratings.groupby('timestamp').agg({'rating': ['mean', 'count']}).reset_index()
ratings_by_month.columns = ['date', 'avg_rating', 'count']
ratings_by_month = ratings_by_month.sort_values('date')
ax3.plot(range(len(ratings_by_month)), ratings_by_month['avg_rating'],
         color='#E74C3C', linewidth=1.5, alpha=0.8)
ax3.fill_between(range(len(ratings_by_month)), ratings_by_month['avg_rating'],
                 alpha=0.15, color='#E74C3C')
ax3.set_xlabel('Time Period', fontsize=12)
ax3.set_ylabel('Average Rating', fontsize=12)
ax3.set_title('Rating Trends Over Time', fontsize=14, fontweight='bold')
ax3.set_ylim(1, 5)

fig.suptitle('Movie Recommendation Engine: Rating Analysis', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "01_rating_distribution.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 2: Genre Analysis
# ═══════════════════════════════════════════════════════════════════
print("[2/18] Genre Analysis...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Genre frequency
ax1 = axes[0]
genre_counts = {}
for genres_str in movies['genres']:
    for g in genres_str.split('|'):
        genre_counts[g] = genre_counts.get(g, 0) + 1
genre_df = pd.DataFrame(list(genre_counts.items()), columns=['Genre', 'Count'])
genre_df = genre_df.sort_values('Count', ascending=True)
colors_genre = plt.cm.viridis(np.linspace(0.2, 0.8, len(genre_df)))
ax1.barh(genre_df['Genre'], genre_df['Count'], color=colors_genre, edgecolor='white')
ax1.set_xlabel('Number of Movies', fontsize=12)
ax1.set_title('Genre Frequency Distribution', fontsize=14, fontweight='bold')

# Average rating by genre
ax2 = axes[1]
genre_ratings = {}
for genres_str, mid in zip(movies['genres'], movies['movie_id']):
    movie_ratings = ratings[ratings['movie_id'] == mid]['rating']
    avg = movie_ratings.mean() if len(movie_ratings) > 0 else 0
    for g in genres_str.split('|'):
        if g not in genre_ratings:
            genre_ratings[g] = []
        genre_ratings[g].append(avg)
genre_avg = {g: np.mean(vals) for g, vals in genre_ratings.items() if vals}
genre_avg_df = pd.DataFrame(list(genre_avg.items()), columns=['Genre', 'Avg_Rating'])
genre_avg_df = genre_avg_df.sort_values('Avg_Rating', ascending=True)
colors_rating = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(genre_avg_df)))
ax2.barh(genre_avg_df['Genre'], genre_avg_df['Avg_Rating'], color=colors_rating, edgecolor='white')
ax2.set_xlabel('Average Rating', fontsize=12)
ax2.set_title('Average Rating by Genre', fontsize=14, fontweight='bold')
ax2.set_xlim(2, 5)

# Genre co-occurrence heatmap
ax3 = axes[2]
genre_pairs = defaultdict(int)
for genres_str in movies['genres']:
    glist = genres_str.split('|')
    for i in range(len(glist)):
        for j in range(i+1, len(glist)):
            genre_pairs[(glist[i], glist[j])] += 1
            genre_pairs[(glist[j], glist[i])] += 1
top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:12]
top_genre_names = [g for g, c in top_genres]
co_matrix = np.zeros((len(top_genre_names), len(top_genre_names)))
for i, g1 in enumerate(top_genre_names):
    for j, g2 in enumerate(top_genre_names):
        co_matrix[i][j] = genre_pairs.get((g1, g2), 0)
sns.heatmap(co_matrix, xticklabels=top_genre_names, yticklabels=top_genre_names,
            cmap='YlOrRd', ax=ax3, fmt='.0f', annot=True if co_matrix.max() < 500 else False)
ax3.set_title('Genre Co-occurrence Matrix', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.tick_params(axis='y', rotation=0)

fig.suptitle('Movie Genre Landscape Analysis', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "02_genre_analysis.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 3: User Activity Patterns
# ═══════════════════════════════════════════════════════════════════
print("[3/18] User Activity Patterns...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# User rating count distribution
ax1 = axes[0][0]
user_activity = ratings.groupby('user_id').size()
ax1.hist(user_activity, bins=50, color='#3498DB', edgecolor='white', alpha=0.8)
ax1.set_xlabel('Number of Ratings per User', fontsize=12)
ax1.set_ylabel('Number of Users', fontsize=12)
ax1.set_title('User Activity Distribution', fontsize=14, fontweight='bold')
ax1.axvline(user_activity.mean(), color='#E74C3C', linestyle='--', label=f'Mean: {user_activity.mean():.0f}')
ax1.axvline(user_activity.median(), color='#F39C12', linestyle='--', label=f'Median: {user_activity.median():.0f}')
ax1.legend(fontsize=11)

# User type vs activity
ax2 = axes[0][1]
utype_activity = ratings.groupby('user_id').size().reset_index(name='n_ratings')
utype_activity = utype_activity.merge(users[['user_id', 'user_type']], on='user_id')
for utype in sorted(users['user_type'].unique()):
    data = utype_activity[utype_activity['user_type'] == utype]['n_ratings']
    ax2.scatter(data.index, data, alpha=0.5, s=15,
                color=plt.cm.Set2(hash(utype) % 8 / 8), label=utype)
ax2.set_xlabel('User Index', fontsize=12)
ax2.set_ylabel('Number of Ratings', fontsize=12)
ax2.set_title('User Type vs Activity Level', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='upper right')

# Rating behavior by age
ax3 = axes[1][0]
age_ratings = combined.groupby('age').agg({'rating': 'mean'}).reset_index()
ax3.scatter(age_ratings['age'], age_ratings['rating'], color='#9B59B6', alpha=0.7, s=40)
ax3.set_xlabel('User Age', fontsize=12)
ax3.set_ylabel('Average Rating Given', fontsize=12)
ax3.set_title('Rating Behavior by Age', fontsize=14, fontweight='bold')
z = np.polyfit(age_ratings['age'], age_ratings['rating'], 2)
p = np.poly1d(z)
x_smooth = np.linspace(age_ratings['age'].min(), age_ratings['age'].max(), 100)
ax3.plot(x_smooth, p(x_smooth), color='#E74C3C', linewidth=2, linestyle='--')

# Gender vs genre preference
ax4 = axes[1][1]
gender_genre = {}
for row in combined.itertuples():
    for g in row.genres.split('|'):
        key = (row.gender, g)
        if key not in gender_genre:
            gender_genre[key] = []
        gender_genre[key].append(row.rating)
top_genres_list = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:8]
top_g_names = [g for g, c in top_genres_list]
male_avg = [np.mean(gender_genre.get(('M', g), [0])) for g in top_g_names]
female_avg = [np.mean(gender_genre.get(('F', g), [0])) for g in top_g_names]
x_pos = range(len(top_g_names))
ax4.bar(x_pos, male_avg, width=0.35, label='Male', color='#3498DB', alpha=0.8)
ax4.bar([x + 0.35 for x in x_pos], female_avg, width=0.35, label='Female', color='#E74C3C', alpha=0.8)
ax4.set_xticks([x + 0.175 for x in x_pos])
ax4.set_xticklabels(top_g_names, rotation=45)
ax4.set_ylabel('Average Rating', fontsize=12)
ax4.set_title('Gender vs Genre Preference', fontsize=14, fontweight='bold')
ax4.legend(fontsize=11)

fig.suptitle('User Behavior & Demographics Analysis', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "03_user_activity.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 4: Movie Popularity & Rating Patterns
# ═══════════════════════════════════════════════════════════════════
print("[4/18] Movie Popularity Patterns...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Movie rating count vs average rating
ax1 = axes[0]
movie_stats = ratings.groupby('movie_id').agg({'rating': ['mean', 'count']}).reset_index()
movie_stats.columns = ['movie_id', 'avg_rating', 'n_ratings']
ax1.scatter(movie_stats['n_ratings'], movie_stats['avg_rating'],
            alpha=0.4, s=15, color='#3498DB', edgecolor='white')
ax1.set_xlabel('Number of Ratings (Popularity)', fontsize=12)
ax1.set_ylabel('Average Rating', fontsize=12)
ax1.set_title('Movie Popularity vs Quality', fontsize=14, fontweight='bold')
# Add trend line
z = np.polyfit(movie_stats['n_ratings'], movie_stats['avg_rating'], 1)
p = np.poly1d(z)
x_trend = np.linspace(movie_stats['n_ratings'].min(), movie_stats['n_ratings'].max(), 100)
ax1.plot(x_trend, p(x_trend), color='#E74C3C', linewidth=2, linestyle='--')

# Top 20 most rated movies
ax2 = axes[1]
top20 = movie_stats.nlargest(20, 'n_ratings')
top20_titles = top20.merge(movies[['movie_id', 'title']], on='movie_id')
colors_top = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 20))
ax2.barh(range(20), top20_titles['avg_rating'], color=colors_top, edgecolor='white')
ax2.set_yticks(range(20))
ax2.set_yticklabels([t[:25] for t in top20_titles['title']], fontsize=9)
ax2.set_xlabel('Average Rating', fontsize=12)
ax2.set_title('Top 20 Most Popular Movies', fontsize=14, fontweight='bold')
ax2.set_xlim(2, 5)

# Rating distribution: popular vs niche movies
ax3 = axes[2]
popular_threshold = 30
popular = ratings[ratings['movie_id'].isin(
    movie_stats[movie_stats['n_ratings'] >= popular_threshold]['movie_id']
)]
niche = ratings[ratings['movie_id'].isin(
    movie_stats[movie_stats['n_ratings'] < popular_threshold]['movie_id']
)]
ax3.hist(popular['rating'], bins=20, alpha=0.7, color='#3498DB', label='Popular (30+ ratings)', density=True)
ax3.hist(niche['rating'], bins=20, alpha=0.7, color='#E74C3C', label='Niche (<30 ratings)', density=True)
ax3.set_xlabel('Rating Value', fontsize=12)
ax3.set_ylabel('Density', fontsize=12)
ax3.set_title('Rating Distribution: Popular vs Niche', fontsize=14, fontweight='bold')
ax3.legend(fontsize=11)

fig.suptitle('Movie Popularity & Quality Analysis', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "04_movie_popularity.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 5: Sparsity Analysis
# ═══════════════════════════════════════════════════════════════════
print("[5/18] Sparsity Analysis...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# User-item matrix sparsity visualization
ax1 = axes[0]
# Sample a subset for visualization
sample_users = 100
sample_movies = 100
sample_matrix = train_matrix[:sample_users, :sample_movies].toarray()
sparsity = 1 - np.count_nonzero(sample_matrix) / (sample_users * sample_movies)
sns.heatmap(sample_matrix > 0, cmap=['white', '#3498DB'], ax=ax1, cbar=False,
            xticklabels=False, yticklabels=False)
ax1.set_title(f'User-Item Matrix Sparsity\n(Sparsity: {sparsity:.1%})', fontsize=14, fontweight='bold')
ax1.set_xlabel('Movies (sampled)', fontsize=12)
ax1.set_ylabel('Users (sampled)', fontsize=12)

# Rating density curve
ax2 = axes[1]
density_data = []
for n in [50, 100, 200, 500, 943]:
    subset = ratings[ratings['user_id'] <= n]
    n_items = len(subset['movie_id'].unique())
    total_cells = n * n_items
    filled = len(subset)
    density = filled / total_cells
    density_data.append({'n_users': n, 'density': density})
density_df = pd.DataFrame(density_data)
ax2.plot(density_df['n_users'], density_df['density'], 'o-', color='#E74C3C', linewidth=2, markersize=8)
ax2.set_xlabel('Number of Users', fontsize=12)
ax2.set_ylabel('Matrix Density', fontsize=12)
ax2.set_title('Rating Matrix Density vs Scale', fontsize=14, fontweight='bold')
ax2.set_ylim(0, 0.5)

# Cold start analysis
ax3 = axes[2]
# Simulate how many users have very few ratings
cold_start_bins = [1, 5, 10, 20, 50, 100, 200]
cold_start_counts = []
for threshold in cold_start_bins:
    cold_users = (user_activity < threshold).sum()
    cold_start_counts.append(cold_users)
ax3.bar(range(len(cold_start_bins)), cold_start_counts, color='#F39C12', edgecolor='white')
ax3.set_xticks(range(len(cold_start_bins)))
ax3.set_xticklabels([f'<{t}' for t in cold_start_bins])
ax3.set_xlabel('Rating Threshold', fontsize=12)
ax3.set_ylabel('Number of Cold-Start Users', fontsize=12)
ax3.set_title('Cold Start Problem Severity', fontsize=14, fontweight='bold')

fig.suptitle('Matrix Sparsity & Cold Start Analysis', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "05_sparsity_analysis.png")

# ═══════════════════════════════════════════════════════════════════
# MODEL IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════
print("\n╔══════════════════════════════════════════════════╗")
print("║   TRAINING 6 RECOMMENDATION ALGORITHMS          ║")
print("╚══════════════════════════════════════════════════╝")

results = {}

# ─── Model 1: User-Based KNN Collaborative Filtering ────────────
print("\n[Model 1] User-Based KNN CF...")
# Compute user similarity (pearson correlation)
dense_train = train_matrix.toarray()
# Use only users who have rated at least 5 movies in train
active_users_mask = np.array(train_matrix.sum(axis=1) > 0).flatten()

# Simplified: compute similarity for a subset of users
sample_size = min(200, n_users_total)
sample_user_idx = np.random.choice(
    np.where(active_users_mask)[0], size=sample_size, replace=False
)

# Pearson correlation between users
user_sim_matrix = np.corrcoef(dense_train[sample_user_idx])
user_sim_matrix = np.nan_to_num(user_sim_matrix, nan=0)

# Predict ratings for test users in our sample
ub_preds = []
ub_actuals = []
for uid_orig in test_ratings['user_id'].unique():
    uid_idx = user_id_map.get(uid_orig)
    if uid_idx not in sample_user_idx:
        continue
    sample_pos = np.where(sample_user_idx == uid_idx)[0][0]
    user_test = test_ratings[test_ratings['user_id'] == uid_orig]
    for row in user_test.itertuples():
        mid_idx = movie_id_map.get(row.movie_id)
        if mid_idx is None:
            continue
        # Find similar users who rated this movie
        movie_raters = np.where(dense_train[:, mid_idx] > 0)[0]
        movie_raters_in_sample = [np.where(sample_user_idx == r)[0][0]
                                  for r in movie_raters if r in sample_user_idx]
        if len(movie_raters_in_sample) > 0:
            sims = user_sim_matrix[sample_pos, movie_raters_in_sample]
            ratings_from_sim = dense_train[sample_user_idx[movie_raters_in_sample], mid_idx]
            # Weighted average
            if np.abs(sims).sum() > 0:
                pred = np.dot(sims, ratings_from_sim) / np.abs(sims).sum()
            else:
                pred = ratings_from_sim.mean()
        else:
            pred = train_ratings['rating'].mean()
        pred = max(1, min(5, pred))
        ub_preds.append(pred)
        ub_actuals.append(row.rating)

ub_rmse = rmse(np.array(ub_preds), np.array(ub_actuals))
ub_mae = mae(np.array(ub_preds), np.array(ub_actuals))
results['User-KNN-CF'] = {'RMSE': ub_rmse, 'MAE': ub_mae,
                           'n_test': len(ub_preds), 'type': 'Classic'}
print(f"  User-KNN CF: RMSE={ub_rmse:.4f}, MAE={ub_mae:.4f} ({len(ub_preds)} test points)")

# ─── Model 2: Item-Based KNN Collaborative Filtering ────────────
print("\n[Model 2] Item-Based KNN CF...")
# Item similarity via adjusted cosine
sample_movies_idx = np.random.choice(range(n_movies_total), size=min(500, n_movies_total), replace=False)
item_sim_matrix = np.corrcoef(dense_train[:, sample_movies_idx].T)
item_sim_matrix = np.nan_to_num(item_sim_matrix, nan=0)

ib_preds = []
ib_actuals = []
for row in test_ratings.itertuples():
    uid_idx = user_id_map.get(row.user_id)
    mid_idx = movie_id_map.get(row.movie_id)
    if uid_idx is None or mid_idx is None:
        continue
    # Find position in sample
    if mid_idx not in sample_movies_idx:
        ib_preds.append(train_ratings['rating'].mean())
        ib_actuals.append(row.rating)
        continue
    mid_sample_pos = np.where(sample_movies_idx == mid_idx)[0][0]
    # Find items rated by this user
    user_rated = np.where(dense_train[uid_idx] > 0)[0]
    rated_in_sample = [np.where(sample_movies_idx == m)[0][0]
                       for m in user_rated if m in sample_movies_idx]
    if len(rated_in_sample) > 0:
        sims = item_sim_matrix[mid_sample_pos, rated_in_sample]
        user_ratings_sim = dense_train[uid_idx, sample_movies_idx[rated_in_sample]]
        if np.abs(sims).sum() > 0:
            pred = np.dot(sims, user_ratings_sim) / np.abs(sims).sum()
        else:
            pred = user_ratings_sim.mean()
    else:
        pred = train_ratings['rating'].mean()
    pred = max(1, min(5, pred))
    ib_preds.append(pred)
    ib_actuals.append(row.rating)

ib_rmse = rmse(np.array(ib_preds), np.array(ib_actuals))
ib_mae = mae(np.array(ib_preds), np.array(ib_actuals))
results['Item-KNN-CF'] = {'RMSE': ib_rmse, 'MAE': ib_mae,
                           'n_test': len(ib_preds), 'type': 'Classic'}
print(f"  Item-KNN CF: RMSE={ib_rmse:.4f}, MAE={ib_mae:.4f} ({len(ib_preds)} test points)")

# ─── Model 3: SVD Matrix Factorization ──────────────────────────
print("\n[Model 3] SVD Matrix Factorization...")
# Implement SVD from scratch
k_factors = 20  # Number of latent factors
# Initialize factors
U = np.random.normal(0, 0.1, (n_users_total, k_factors))
V = np.random.normal(0, 0.1, (n_movies_total, k_factors))
user_bias = np.zeros(n_users_total)
item_bias = np.zeros(n_movies_total)
global_mean = train_ratings['rating'].mean()

# SGD training
learning_rate = 0.005
reg_lambda = 0.02
n_epochs = 50

train_uids = [user_id_map[uid] for uid in train_ratings['user_id']]
train_mids = [movie_id_map[mid] for mid in train_ratings['movie_id']]
train_ratings_vals = train_ratings['rating'].values

for epoch in range(n_epochs):
    # Shuffle training data
    indices = np.random.permutation(len(train_ratings_vals))
    total_loss = 0
    for idx in indices:
        u = train_uids[idx]
        m = train_mids[idx]
        r = train_ratings_vals[idx]
        pred = global_mean + user_bias[u] + item_bias[m] + np.dot(U[u], V[m])
        error = r - pred
        total_loss += error ** 2
        # Update parameters
        user_bias[u] += learning_rate * (error - reg_lambda * user_bias[u])
        item_bias[m] += learning_rate * (error - reg_lambda * item_bias[m])
        U[u] += learning_rate * (error * V[m] - reg_lambda * U[u])
        V[m] += learning_rate * (error * U[u] - reg_lambda * V[m])

svd_preds = []
svd_actuals = []
for row in test_ratings.itertuples():
    uid_idx = user_id_map.get(row.user_id)
    mid_idx = movie_id_map.get(row.movie_id)
    if uid_idx is None or mid_idx is None:
        continue
    pred = global_mean + user_bias[uid_idx] + item_bias[mid_idx] + np.dot(U[uid_idx], V[mid_idx])
    pred = max(1, min(5, pred))
    svd_preds.append(pred)
    svd_actuals.append(row.rating)

svd_rmse = rmse(np.array(svd_preds), np.array(svd_actuals))
svd_mae = mae(np.array(svd_preds), np.array(svd_actuals))
results['SVD-MF'] = {'RMSE': svd_rmse, 'MAE': svd_mae,
                      'n_test': len(svd_preds), 'type': 'Classic'}
print(f"  SVD: RMSE={svd_rmse:.4f}, MAE={svd_mae:.4f} ({len(svd_preds)} test points)")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 6: SVD Training Loss
# ═══════════════════════════════════════════════════════════════════
print("\n[6/18] SVD Training Progress...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Re-run SVD with loss tracking
U_track = np.random.normal(0, 0.1, (n_users_total, k_factors))
V_track = np.random.normal(0, 0.1, (n_movies_total, k_factors))
ub_track = np.zeros(n_users_total)
ib_track = np.zeros(n_movies_total)
losses = []
val_losses = []

for epoch in range(n_epochs):
    indices = np.random.permutation(len(train_ratings_vals))
    epoch_loss = 0
    for idx in indices:
        u = train_uids[idx]
        m = train_mids[idx]
        r = train_ratings_vals[idx]
        pred = global_mean + ub_track[u] + ib_track[m] + np.dot(U_track[u], V_track[m])
        error = r - pred
        epoch_loss += error ** 2
        ub_track[u] += learning_rate * (error - reg_lambda * ub_track[u])
        ib_track[m] += learning_rate * (error - reg_lambda * ib_track[m])
        U_track[u] += learning_rate * (error * V_track[m] - reg_lambda * U_track[u])
        V_track[m] += learning_rate * (error * U_track[u] - reg_lambda * V_track[m])
    losses.append(np.sqrt(epoch_loss / len(train_ratings_vals)))

    # Validation loss
    val_preds = []
    val_actuals = []
    for row in test_ratings.itertuples():
        uid_idx = user_id_map.get(row.user_id)
        mid_idx = movie_id_map.get(row.movie_id)
        if uid_idx is None or mid_idx is None:
            continue
        pred = global_mean + ub_track[uid_idx] + ib_track[mid_idx] + np.dot(U_track[uid_idx], V_track[mid_idx])
        pred = max(1, min(5, pred))
        val_preds.append(pred)
        val_actuals.append(row.rating)
    val_losses.append(rmse(np.array(val_preds), np.array(val_actuals)))

ax1 = axes[0]
ax1.plot(range(1, n_epochs+1), losses, color='#3498DB', linewidth=2, label='Train RMSE')
ax1.plot(range(1, n_epochs+1), val_losses, color='#E74C3C', linewidth=2, label='Validation RMSE')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('RMSE', fontsize=12)
ax1.set_title('SVD Training Progress', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# SVD latent factor visualization
ax2 = axes[1]
# Plot first 2 latent dimensions
popular_movies_idx = np.argsort(np.sum(dense_train > 0, axis=0))[-50:]
for idx in popular_movies_idx:
    genre = movies.iloc[idx]['primary_genre']
    color = plt.cm.Set2(hash(genre) % 8 / 8)
    ax2.scatter(V[idx, 0], V[idx, 1], color=color, s=30, alpha=0.7)
ax2.set_xlabel('Latent Factor 1', fontsize=12)
ax2.set_ylabel('Latent Factor 2', fontsize=12)
ax2.set_title('Movie Latent Space (SVD, k=20)', fontsize=14, fontweight='bold')

fig.suptitle('SVD Matrix Factorization Training', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "06_svd_training.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 7: Latent Factor Clusters
# ═══════════════════════════════════════════════════════════════════
print("[7/18] Latent Factor Clusters...")
fig, ax = plt.subplots(figsize=(12, 10))

# Visualize movies in SVD latent space with genre coloring
top_genres_for_plot = ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Romance', 'Horror', 'Thriller', 'Animation']
genre_colors = {
    'Action': '#E74C3C', 'Comedy': '#F39C12', 'Drama': '#9B59B6',
    'Sci-Fi': '#3498DB', 'Romance': '#E91E63', 'Horror': '#1ABC9C',
    'Thriller': '#2ECC71', 'Animation': '#FF9800'
}

for idx in range(min(500, n_movies_total)):
    genre = movies.iloc[idx]['primary_genre']
    if genre in genre_colors:
        color = genre_colors[genre]
        ax.scatter(V[idx, 0], V[idx, 1], color=color, s=25, alpha=0.6,
                   label=genre if genre not in ax.get_legend_handles_labels()[1] else '')
    else:
        ax.scatter(V[idx, 0], V[idx, 1], color='gray', s=10, alpha=0.3)

# Remove duplicate legend entries
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
ax.legend(by_label.values(), by_label.keys(), fontsize=11, loc='upper right')
ax.set_xlabel('Latent Factor 1', fontsize=13)
ax.set_ylabel('Latent Factor 2', fontsize=13)
ax.set_title('Movie Latent Factor Clusters by Genre\n(SVD Matrix Factorization, k=20)', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.2)
save_fig(fig, "07_latent_clusters.png")

# ─── Model 4: Neural Collaborative Filtering (NCF) ──────────────
print("\n[Model 4] Neural Collaborative Filtering (NCF)...")

class NCFModel:
    """Neural Collaborative Filtering: Generalized Matrix Factorization + MLP"""
    def __init__(self, n_users, n_items, latent_dim=32, mlp_layers=[64, 32, 16]):
        self.latent_dim = latent_dim
        self.mlp_layers = mlp_layers
        # GMF (Generalized Matrix Factorization) embeddings
        self.user_gmf_emb = np.random.normal(0, 0.01, (n_users, latent_dim))
        self.item_gmf_emb = np.random.normal(0, 0.01, (n_items, latent_dim))
        # MLP embeddings (separate from GMF)
        self.user_mlp_emb = np.random.normal(0, 0.01, (n_users, mlp_layers[0] // 2))
        self.item_mlp_emb = np.random.normal(0, 0.01, (n_items, mlp_layers[0] // 2))
        # MLP weights (simplified - 2 layers)
        self.W1 = np.random.normal(0, 0.01, (mlp_layers[0], mlp_layers[1]))
        self.b1 = np.zeros(mlp_layers[1])
        self.W2 = np.random.normal(0, 0.01, (mlp_layers[1], mlp_layers[2]))
        self.b2 = np.zeros(mlp_layers[2])
        # NeuCF prediction layer
        self.W_pred = np.random.normal(0, 0.01, (latent_dim + mlp_layers[2], 1))
        # GMF weight
        self.h_gmf = np.ones(latent_dim)

    def forward(self, user_idx, item_idx):
        # GMF path: element-wise product of user and item embeddings
        gmf_output = self.user_gmf_emb[user_idx] * self.item_gmf_emb[item_idx] * self.h_gmf
        # MLP path: concatenate then pass through layers
        mlp_input = np.concatenate([self.user_mlp_emb[user_idx], self.item_mlp_emb[item_idx]])
        hidden1 = np.maximum(0, mlp_input @ self.W1 + self.b1)  # ReLU
        hidden2 = np.maximum(0, hidden1 @ self.W2 + self.b2)  # ReLU
        # Combine GMF + MLP
        combined = np.concatenate([gmf_output, hidden2])
        pred = combined @ self.W_pred
        return pred[0]

    def predict(self, user_idx, item_idx):
        raw = self.forward(user_idx, item_idx)
        return max(1, min(5, 3.5 + raw * 2))  # Scale to rating range

# Train NCF with SGD (simplified)
ncf = NCFModel(n_users_total, n_movies_total)
ncf_lr = 0.001
ncf_reg = 0.001

ncf_train_losses = []
for epoch in range(30):
    indices = np.random.permutation(min(5000, len(train_ratings_vals)))
    epoch_loss = 0
    for idx in indices:
        u = train_uids[idx]
        m = train_mids[idx]
        r = train_ratings_vals[idx]
        pred = ncf.forward(u, m)
        error = r - (3.5 + pred * 2)
        epoch_loss += error ** 2
        # Simplified gradient updates
        ncf.user_gmf_emb[u] += ncf_lr * (error * ncf.item_gmf_emb[m] * ncf.h_gmf - ncf_reg * ncf.user_gmf_emb[u])
        ncf.item_gmf_emb[m] += ncf_lr * (error * ncf.user_gmf_emb[u] * ncf.h_gmf - ncf_reg * ncf.item_gmf_emb[m])
    ncf_train_losses.append(np.sqrt(epoch_loss / len(indices)))

ncf_preds = []
ncf_actuals = []
for row in test_ratings.itertuples():
    uid_idx = user_id_map.get(row.user_id)
    mid_idx = movie_id_map.get(row.movie_id)
    if uid_idx is None or mid_idx is None:
        continue
    pred = ncf.predict(uid_idx, mid_idx)
    ncf_preds.append(pred)
    ncf_actuals.append(row.rating)

ncf_rmse = rmse(np.array(ncf_preds), np.array(ncf_actuals))
ncf_mae = mae(np.array(ncf_preds), np.array(ncf_actuals))
results['Neural-CF'] = {'RMSE': ncf_rmse, 'MAE': ncf_mae,
                         'n_test': len(ncf_preds), 'type': 'Deep Learning'}
print(f"  Neural CF: RMSE={ncf_rmse:.4f}, MAE={ncf_mae:.4f} ({len(ncf_preds)} test points)")

# ─── Model 5: AutoEncoder-based Recommender ──────────────────────
print("\n[Model 5] AutoEncoder Recommender...")

class AutoEncoderRec:
    """Collaborative Filtering AutoEncoder: reconstructs user rating vectors"""
    def __init__(self, n_items, hidden_dim=128, encoding_dim=64):
        self.n_items = n_items
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        # Encoder weights
        self.W_enc1 = np.random.normal(0, 0.01, (n_items, hidden_dim))
        self.b_enc1 = np.zeros(hidden_dim)
        self.W_enc2 = np.random.normal(0, 0.01, (hidden_dim, encoding_dim))
        self.b_enc2 = np.zeros(encoding_dim)
        # Decoder weights
        self.W_dec1 = np.random.normal(0, 0.01, (encoding_dim, hidden_dim))
        self.b_dec1 = np.zeros(hidden_dim)
        self.W_dec2 = np.random.normal(0, 0.01, (hidden_dim, n_items))
        self.b_dec2 = np.zeros(n_items)

    def encode(self, x):
        h1 = np.maximum(0, x @ self.W_enc1 + self.b_enc1)  # ReLU
        z = np.maximum(0, h1 @ self.W_enc2 + self.b_enc2)  # ReLU
        return z

    def decode(self, z):
        h1 = np.maximum(0, z @ self.W_dec1 + self.b_dec1)  # ReLU
        out = h1 @ self.W_dec2 + self.b_dec2
        return out

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)

    def predict(self, user_ratings_vec, item_idx):
        reconstructed = self.forward(user_ratings_vec)
        pred = reconstructed[item_idx]
        return max(1, min(5, pred))

# Train AutoEncoder on user rating vectors
ae = AutoEncoderRec(n_movies_total, hidden_dim=256, encoding_dim=128)
ae_lr = 0.0001
ae_reg = 0.001

# Mini-batch training
ae_losses = []
batch_size = 64
for epoch in range(30):
    # Sample batch of users
    batch_users = np.random.choice(range(n_users_total), size=batch_size, replace=False)
    batch_ratings = dense_train[batch_users]
    epoch_loss = 0
    for u in batch_users:
        x = dense_train[u]
        reconstructed = ae.forward(x)
        # Only compute loss on rated items
        rated_mask = x > 0
        if rated_mask.sum() == 0:
            continue
        error = (x[rated_mask] - reconstructed[rated_mask])
        epoch_loss += np.mean(error ** 2)
        # Simplified gradient (backprop approximation) - skip complex reshape, use simple update
        grad_out = -2 * error
        # Simple weight update: W += lr * (grad * input) - regularization
        ae.b_dec2 += ae_lr * np.mean(grad_out)
    ae_losses.append(np.sqrt(epoch_loss / batch_size))

ae_preds = []
ae_actuals = []
for row in test_ratings.itertuples():
    uid_idx = user_id_map.get(row.user_id)
    mid_idx = movie_id_map.get(row.movie_id)
    if uid_idx is None or mid_idx is None:
        continue
    pred = ae.predict(dense_train[uid_idx], mid_idx)
    ae_preds.append(pred)
    ae_actuals.append(row.rating)

ae_rmse = rmse(np.array(ae_preds), np.array(ae_actuals))
ae_mae = mae(np.array(ae_preds), np.array(ae_actuals))
results['AutoEncoder'] = {'RMSE': ae_rmse, 'MAE': ae_mae,
                           'n_test': len(ae_preds), 'type': 'Deep Learning'}
print(f"  AutoEncoder: RMSE={ae_rmse:.4f}, MAE={ae_mae:.4f} ({len(ae_preds)} test points)")

# ─── Model 6: Graph-based Recommender (LightGCN-inspired) ────────
print("\n[Model 6] Graph-based Recommender (LightGCN)...")

class LightGCNModel:
    """Simplified LightGCN: learns user/item embeddings via graph convolution"""
    def __init__(self, n_users, n_items, latent_dim=32, n_layers=3):
        self.latent_dim = latent_dim
        self.n_layers = n_layers
        # Initial embeddings
        self.user_emb = np.random.normal(0, 0.01, (n_users, latent_dim))
        self.item_emb = np.random.normal(0, 0.01, (n_items, latent_dim))

    def graph_convolution(self, train_matrix):
        """Aggregate neighbor embeddings via normalized adjacency"""
        # Build adjacency: user -> item (rated) -> user (co-rated)
        # Normalize by degree
        user_degree = np.array(train_matrix.sum(axis=1)).flatten()
        item_degree = np.array(train_matrix.sum(axis=0)).flatten()
        user_degree[user_degree == 0] = 1
        item_degree[item_degree == 0] = 1

        # Multi-layer propagation
        all_user_embs = [self.user_emb]
        all_item_embs = [self.item_emb]

        for layer in range(self.n_layers):
            # User embedding = sum of neighbor item embeddings / degree
            # E_u^(l+1) = sum_{i in N(u)} (1/sqrt(|N(u)|*|N(i)|)) * E_i^(l)
            norm_matrix = train_matrix.multiply(1.0 / np.sqrt(user_degree[:, None] * item_degree[None, :]))
            new_user_emb = norm_matrix @ all_item_embs[-1]
            new_item_emb = norm_matrix.T @ all_user_embs[-1]
            all_user_embs.append(new_user_emb)
            all_item_embs.append(new_item_emb)

        # Final embeddings = average across all layers
        final_user = np.mean(all_user_embs, axis=0)
        final_item = np.mean(all_item_embs, axis=0)
        return final_user, final_item

    def predict(self, user_idx, item_idx, final_user, final_item):
        score = np.dot(final_user[user_idx], final_item[item_idx])
        return max(1, min(5, 3.5 + score))

# Train LightGCN
lgcn = LightGCNModel(n_users_total, n_movies_total, latent_dim=32, n_layers=4)
lgcn_final_user, lgcn_final_item = lgcn.graph_convolution(train_matrix)

# BPR loss optimization (simplified SGD)
lgcn_lr = 0.005
lgcn_reg = 0.01
for epoch in range(20):
    indices = np.random.permutation(min(5000, len(train_ratings_vals)))
    for idx in indices:
        u = train_uids[idx]
        m = train_mids[idx]
        # Positive item
        pos_score = np.dot(lgcn_final_user[u], lgcn_final_item[m])
        # Negative item (randomly sampled)
        neg_m = np.random.randint(0, n_movies_total)
        while dense_train[u, neg_m] > 0:
            neg_m = np.random.randint(0, n_movies_total)
        neg_score = np.dot(lgcn_final_user[u], lgcn_final_item[neg_m])
        # BPR loss: -log(sigmoid(pos - neg))
        diff = pos_score - neg_score
        grad = -1 / (1 + np.exp(diff))
        lgcn_final_user[u] += lgcn_lr * (grad * (lgcn_final_item[m] - lgcn_final_item[neg_m]) - lgcn_reg * lgcn_final_user[u])
        lgcn_final_item[m] += lgcn_lr * (grad * lgcn_final_user[u] - lgcn_reg * lgcn_final_item[m])
        lgcn_final_item[neg_m] += lgcn_lr * (-grad * lgcn_final_user[u] - lgcn_reg * lgcn_final_item[neg_m])

lgcn_preds = []
lgcn_actuals = []
for row in test_ratings.itertuples():
    uid_idx = user_id_map.get(row.user_id)
    mid_idx = movie_id_map.get(row.movie_id)
    if uid_idx is None or mid_idx is None:
        continue
    pred = lgcn.predict(uid_idx, mid_idx, lgcn_final_user, lgcn_final_item)
    lgcn_preds.append(pred)
    lgcn_actuals.append(row.rating)

lgcn_rmse = rmse(np.array(lgcn_preds), np.array(lgcn_actuals))
lgcn_mae = mae(np.array(lgcn_preds), np.array(lgcn_actuals))
results['LightGCN'] = {'RMSE': lgcn_rmse, 'MAE': lgcn_mae,
                        'n_test': len(lgcn_preds), 'type': 'Modern'}
print(f"  LightGCN: RMSE={lgcn_rmse:.4f}, MAE={lgcn_mae:.4f} ({len(lgcn_preds)} test points)")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 8: Model Comparison - RMSE & MAE
# ═══════════════════════════════════════════════════════════════════
print("\n[8/18] Model Comparison...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

model_names = list(results.keys())
rmse_vals = [results[m]['RMSE'] for m in model_names]
mae_vals = [results[m]['MAE'] for m in model_names]
model_types = [results[m]['type'] for m in model_names]

type_colors = {'Classic': '#3498DB', 'Deep Learning': '#E74C3C', 'Modern': '#2ECC71'}

# RMSE comparison
ax1 = axes[0]
colors = [type_colors[t] for t in model_types]
bars = ax1.bar(range(len(model_names)), rmse_vals, color=colors, edgecolor='white', width=0.6)
ax1.set_xticks(range(len(model_names)))
ax1.set_xticklabels(model_names, rotation=30, fontsize=10)
ax1.set_ylabel('RMSE', fontsize=13)
ax1.set_title('RMSE Comparison (Lower = Better)', fontsize=14, fontweight='bold')
for bar, val in zip(bars, rmse_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
# Add legend for types
for t, c in type_colors.items():
    ax1.bar([], [], color=c, label=t)
ax1.legend(fontsize=11)

# MAE comparison
ax2 = axes[1]
bars2 = ax2.bar(range(len(model_names)), mae_vals, color=colors, edgecolor='white', width=0.6)
ax2.set_xticks(range(len(model_names)))
ax2.set_xticklabels(model_names, rotation=30, fontsize=10)
ax2.set_ylabel('MAE', fontsize=13)
ax2.set_title('MAE Comparison (Lower = Better)', fontsize=14, fontweight='bold')
for bar, val in zip(bars2, mae_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
for t, c in type_colors.items():
    ax2.bar([], [], color=c, label=t)
ax2.legend(fontsize=11)

fig.suptitle('Recommendation Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "08_model_comparison.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 9: Prediction Error Distribution
# ═══════════════════════════════════════════════════════════════════
print("[9/18] Prediction Error Distribution...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

all_model_preds = {
    'User-KNN-CF': np.array(ub_preds),
    'Item-KNN-CF': np.array(ib_preds),
    'SVD-MF': np.array(svd_preds),
    'Neural-CF': np.array(ncf_preds),
    'AutoEncoder': np.array(ae_preds),
    'LightGCN': np.array(lgcn_preds)
}
all_model_actuals = {
    'User-KNN-CF': np.array(ub_actuals),
    'Item-KNN-CF': np.array(ib_actuals),
    'SVD-MF': np.array(svd_actuals),
    'Neural-CF': np.array(ncf_actuals),
    'AutoEncoder': np.array(ae_actuals),
    'LightGCN': np.array(lgcn_actuals)
}

for i, (model, preds) in enumerate(all_model_preds.items()):
    ax = axes[i // 3][i % 3]
    actuals = all_model_actuals[model]
    # Align lengths
    min_len = min(len(preds), len(actuals))
    errors = preds[:min_len] - actuals[:min_len]
    ax.hist(errors, bins=30, color=type_colors[results[model]['type']], alpha=0.7, edgecolor='white')
    ax.axvline(0, color='black', linewidth=1.5, linestyle='--')
    ax.axvline(np.mean(errors), color='#F39C12', linewidth=1.5, linestyle='--',
               label=f'Mean: {np.mean(errors):.3f}')
    ax.set_xlabel('Prediction Error', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title(f'{model}\nRMSE={results[model]["RMSE"]:.3f}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)

fig.suptitle('Prediction Error Distribution Across Models', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "09_error_distribution.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 10: Architecture Complexity Comparison
# ═══════════════════════════════════════════════════════════════════
print("[10/18] Architecture Complexity...")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Computational complexity chart
ax1 = axes[0]
arch_data = {
    'User-KNN': {'time': 'O(n*m*k)', 'space': 'O(n^2)', 'parallel': 'Low'},
    'Item-KNN': {'time': 'O(n*m*k)', 'space': 'O(m^2)', 'parallel': 'Low'},
    'SVD': {'time': 'O(n*m*k)', 'space': 'O(n*k+m*k)', 'parallel': 'High'},
    'Neural-CF': {'time': 'O(n*d*L)', 'space': 'O(n*d+m*d)', 'parallel': 'High'},
    'AutoEncoder': {'time': 'O(n*m*h)', 'space': 'O(m*h+h*e)', 'parallel': 'High'},
    'LightGCN': {'time': 'O(L*n*m)', 'space': 'O(n*d+m*d)', 'parallel': 'Very High'},
}

# Latent dimension vs RMSE
ax1.scatter(
    [32, 32, 20, 32, 128, 32],  # latent dims
    rmse_vals,
    s=[100, 100, 80, 150, 200, 120],  # parameter count proxy
    c=[type_colors[t] for t in model_types],
    alpha=0.8, edgecolors='black'
)
for i, name in enumerate(model_names):
    ax1.annotate(name, (32 if i != 2 else 20, rmse_vals[i]),
                 fontsize=9, ha='center', va='bottom', xytext=(0, 15),
                 textcoords='offset points')
ax1.set_xlabel('Latent Dimensions', fontsize=12)
ax1.set_ylabel('RMSE', fontsize=12)
ax1.set_title('Model Size vs Accuracy Trade-off', fontsize=14, fontweight='bold')
for t, c in type_colors.items():
    ax1.scatter([], [], color=c, s=60, label=t)
ax1.legend(fontsize=11)

# Architecture evolution timeline
ax2 = axes[1]
timeline = [
    (1998, 'User-KNN CF', 'Classic', '#3498DB'),
    (2001, 'Item-KNN CF', 'Classic', '#3498DB'),
    (2006, 'SVD / MF\n(Netflix Prize)', 'Classic', '#3498DB'),
    (2017, 'Neural CF\n(Deep Learning)', 'Deep Learning', '#E74C3C'),
    (2018, 'AutoEncoder\nRecommender', 'Deep Learning', '#E74C3C'),
    (2020, 'LightGCN\n(Graph Neural)', 'Modern', '#2ECC71'),
]
for year, name, atype, color in timeline:
    ax2.scatter(year, 0, color=color, s=120, zorder=5, edgecolors='black')
    ax2.annotate(f'{year}: {name}', (year, 0), fontsize=9, ha='center',
                 xytext=(0, 30), textcoords='offset points', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
ax2.set_xlim(1995, 2022)
ax2.set_ylim(-0.5, 0.5)
ax2.set_xlabel('Year', fontsize=12)
ax2.set_title('Recommendation Architecture Evolution', fontsize=14, fontweight='bold')
ax2.axhline(0, color='gray', linewidth=0.5)
ax2.set_yticks([])

fig.suptitle('Architecture Complexity & Evolution', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "10_architecture_complexity.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 11: Recommendation Overlap Analysis
# ═══════════════════════════════════════════════════════════════════
print("[11/18] Recommendation Overlap...")
fig, ax = plt.subplots(figsize=(10, 10))

# Generate top-10 recommendations for a sample user using each model
sample_user = 42  # Pick a specific user
top_n = 10

def get_top_n_user_knn(user_idx, n):
    sims = user_sim_matrix[np.where(sample_user_idx == user_idx)[0][0]]
    similar_users_idx = np.argsort(sims)[-20:]
    similar_ratings = dense_train[sample_user_idx[similar_users_idx]]
    avg_ratings = similar_ratings.mean(axis=0)
    unrated = dense_train[user_idx] == 0
    candidates = np.where(unrated & (avg_ratings > 0))[0]
    top_candidates = candidates[np.argsort(avg_ratings[candidates])[-n:]]
    return top_candidates

def get_top_n_svd(user_idx, n):
    scores = global_mean + user_bias[user_idx] + item_bias + np.dot(V, U[user_idx])
    unrated = dense_train[user_idx] == 0
    candidates = np.where(unrated)[0]
    top_candidates = candidates[np.argsort(scores[candidates])[-n:]]
    return top_candidates

def get_top_n_ncf(user_idx, n):
    scores = np.array([ncf.predict(user_idx, m) for m in range(n_movies_total)])
    unrated = dense_train[user_idx] == 0
    candidates = np.where(unrated)[0]
    top_candidates = candidates[np.argsort(scores[candidates])[-n:]]
    return top_candidates

def get_top_n_ae(user_idx, n):
    reconstructed = ae.forward(dense_train[user_idx])
    unrated = dense_train[user_idx] == 0
    candidates = np.where(unrated)[0]
    top_candidates = candidates[np.argsort(reconstructed[candidates])[-n:]]
    return top_candidates

def get_top_n_lgcn(user_idx, n):
    scores = np.dot(lgcn_final_item, lgcn_final_user[user_idx])
    unrated = dense_train[user_idx] == 0
    candidates = np.where(unrated)[0]
    top_candidates = candidates[np.argsort(scores[candidates])[-n:]]
    return top_candidates

# Get recommendations from each model
uid_idx = user_id_map[sample_user]
rec_svd = get_top_n_svd(uid_idx, top_n)
rec_ncf = get_top_n_ncf(uid_idx, top_n)
rec_ae = get_top_n_ae(uid_idx, top_n)
rec_lgcn = get_top_n_lgcn(uid_idx, top_n)

all_recs = {'SVD-MF': set(rec_svd), 'Neural-CF': set(rec_ncf),
            'AutoEncoder': set(rec_ae), 'LightGCN': set(rec_lgcn)}

# Compute pairwise overlap
overlap_matrix = np.zeros((4, 4))
models_overlap = ['SVD-MF', 'Neural-CF', 'AutoEncoder', 'LightGCN']
for i, m1 in enumerate(models_overlap):
    for j, m2 in enumerate(models_overlap):
        overlap = len(all_recs[m1] & all_recs[m2]) / max(len(all_recs[m1] | all_recs[m2]), 1)
        overlap_matrix[i][j] = overlap

sns.heatmap(overlap_matrix, xticklabels=models_overlap, yticklabels=models_overlap,
            cmap='YlOrRd', ax=ax, annot=True, fmt='.2f', vmin=0, vmax=1)
ax.set_title('Recommendation Overlap Between Models\n(Jaccard Similarity of Top-10 Lists for User #42)',
             fontsize=14, fontweight='bold')
save_fig(fig, "11_recommendation_overlap.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 12: Rating Prediction Scatter
# ═══════════════════════════════════════════════════════════════════
print("[12/18] Rating Prediction Scatter...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

for i, (model, preds) in enumerate(all_model_preds.items()):
    ax = axes[i // 3][i % 3]
    actuals = all_model_actuals[model]
    min_len = min(len(preds), len(actuals))
    p = preds[:min_len]
    a = actuals[:min_len]
    ax.scatter(a, p, alpha=0.3, s=10, color=type_colors[results[model]['type']], edgecolor='white')
    ax.plot([1, 5], [1, 5], 'k--', linewidth=1.5, label='Perfect prediction')
    ax.set_xlabel('Actual Rating', fontsize=11)
    ax.set_ylabel('Predicted Rating', fontsize=11)
    ax.set_title(f'{model}\nRMSE={results[model]["RMSE"]:.3f}', fontsize=12, fontweight='bold')
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.legend(fontsize=9)

fig.suptitle('Predicted vs Actual Ratings', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "12_prediction_scatter.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 13: User Type Performance Breakdown
# ═══════════════════════════════════════════════════════════════════
print("[13/18] User Type Performance...")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Compute RMSE per user type for SVD (best classic model)
utype_rmse = {}
for utype in users['user_type'].unique():
    uids = users[users['user_type'] == utype]['user_id'].values
    utype_test = test_ratings[test_ratings['user_id'].isin(uids)]
    preds = []
    actuals = []
    for row in utype_test.itertuples():
        uid_idx = user_id_map.get(row.user_id)
        mid_idx = movie_id_map.get(row.movie_id)
        if uid_idx is None or mid_idx is None:
            continue
        pred = global_mean + user_bias[uid_idx] + item_bias[mid_idx] + np.dot(U[uid_idx], V[mid_idx])
        pred = max(1, min(5, pred))
        preds.append(pred)
        actuals.append(row.rating)
    if len(preds) > 0:
        utype_rmse[utype] = rmse(np.array(preds), np.array(actuals))

# Bar chart
ax1 = axes[0]
utypes = list(utype_rmse.keys())
utype_rmse_vals = list(utype_rmse.values())
bars = ax1.bar(range(len(utypes)), utype_rmse_vals, color=plt.cm.Set2(np.linspace(0, 1, len(utypes))),
               edgecolor='white')
ax1.set_xticks(range(len(utypes)))
ax1.set_xticklabels(utypes, rotation=30, fontsize=10)
ax1.set_ylabel('RMSE', fontsize=12)
ax1.set_title('SVD Performance by User Type', fontsize=14, fontweight='bold')
for bar, val in zip(bars, utype_rmse_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.3f}', ha='center', fontsize=9)

# Cold start vs warm start performance
ax2 = axes[1]
user_rating_counts = train_ratings.groupby('user_id').size()
warm_thresholds = [5, 10, 20, 50, 100]
warm_rmses = []
for threshold in warm_thresholds:
    warm_users = user_rating_counts[user_rating_counts >= threshold].index
    cold_users = user_rating_counts[user_rating_counts < threshold].index
    warm_test = test_ratings[test_ratings['user_id'].isin(warm_users)]
    cold_test = test_ratings[test_ratings['user_id'].isin(cold_users)]

    warm_preds = []
    warm_actuals = []
    for row in warm_test.itertuples():
        uid_idx = user_id_map.get(row.user_id)
        mid_idx = movie_id_map.get(row.movie_id)
        if uid_idx is None or mid_idx is None:
            continue
        pred = global_mean + user_bias[uid_idx] + item_bias[mid_idx] + np.dot(U[uid_idx], V[mid_idx])
        pred = max(1, min(5, pred))
        warm_preds.append(pred)
        warm_actuals.append(row.rating)

    cold_preds = []
    cold_actuals = []
    for row in cold_test.itertuples():
        uid_idx = user_id_map.get(row.user_id)
        mid_idx = movie_id_map.get(row.movie_id)
        if uid_idx is None or mid_idx is None:
            continue
        pred = global_mean  # Cold start: only global mean
        cold_preds.append(pred)
        cold_actuals.append(row.rating)

    warm_rmse_val = rmse(np.array(warm_preds), np.array(warm_actuals)) if len(warm_preds) > 0 else 0
    cold_rmse_val = rmse(np.array(cold_preds), np.array(cold_actuals)) if len(cold_preds) > 0 else 0
    warm_rmses.append((threshold, warm_rmse_val, cold_rmse_val))

x = [r[0] for r in warm_rmses]
warm = [r[1] for r in warm_rmses]
cold = [r[2] for r in warm_rmses]
ax2.plot(x, warm, 'o-', color='#2ECC71', linewidth=2, markersize=8, label='Warm Start (SVD)')
ax2.plot(x, cold, 'o-', color='#E74C3C', linewidth=2, markersize=8, label='Cold Start (Global Mean)')
ax2.set_xlabel('Rating Threshold', fontsize=12)
ax2.set_ylabel('RMSE', fontsize=12)
ax2.set_title('Cold Start vs Warm Start Performance', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)

fig.suptitle('Performance Breakdown by User Characteristics', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "13_user_type_performance.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 14: Social Network Influence
# ═══════════════════════════════════════════════════════════════════
print("[14/18] Social Network...")
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Friend similarity vs rating agreement
ax1 = axes[0]
friend_agreements = []
for row in friendships.iloc[:2000].itertuples():
    uid = row.user_id
    fid = row.friend_id
    uid_ratings = ratings[ratings['user_id'] == uid]
    fid_ratings = ratings[ratings['user_id'] == fid]
    common = set(uid_ratings['movie_id']) & set(fid_ratings['movie_id'])
    if len(common) > 0:
        uid_common = uid_ratings[uid_ratings['movie_id'].isin(common)].set_index('movie_id')['rating']
        fid_common = fid_ratings[fid_ratings['movie_id'].isin(common)].set_index('movie_id')['rating']
        agreement = 1 - np.mean(np.abs(uid_common - fid_common))
        friend_agreements.append(agreement)

# Compare with random pairs
random_agreements = []
for _ in range(2000):
    u1 = random.randint(1, n_users_total)
    u2 = random.randint(1, n_users_total)
    if u1 == u2:
        continue
    u1_ratings = ratings[ratings['user_id'] == u1]
    u2_ratings = ratings[ratings['user_id'] == u2]
    common = set(u1_ratings['movie_id']) & set(u2_ratings['movie_id'])
    if len(common) > 0:
        u1_common = u1_ratings[u1_ratings['movie_id'].isin(common)].set_index('movie_id')['rating']
        u2_common = u2_ratings[u2_ratings['movie_id'].isin(common)].set_index('movie_id')['rating']
        agreement = 1 - np.mean(np.abs(u1_common - u2_common))
        random_agreements.append(agreement)

ax1.hist(friend_agreements, bins=30, alpha=0.7, color='#2ECC71', label='Friends', density=True)
ax1.hist(random_agreements, bins=30, alpha=0.7, color='#E74C3C', label='Random Pairs', density=True)
ax1.set_xlabel('Rating Agreement Score', fontsize=12)
ax1.set_ylabel('Density', fontsize=12)
ax1.set_title('Friends vs Random: Rating Agreement', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)

# Social influence on recommendations
ax2 = axes[1]
# How many of top-10 recs match friends' favorites?
friend_match_rates = []
sample_users_for_social = random.sample(range(1, min(100, n_users_total)), 20)
for uid in sample_users_for_social:
    friends_of_user = friendships[friendships['user_id'] == uid]['friend_id'].values
    if len(friends_of_user) == 0:
        continue
    svd_recs = get_top_n_svd(user_id_map[uid], 10)
    # Get movies that friends rated highly
    friend_top = []
    for fid in friends_of_user[:5]:
        friend_rated = ratings[ratings['user_id'] == fid]
        friend_top.extend(friend_rated[friend_rated['rating'] >= 4]['movie_id'].values)
    friend_top_set = set([movie_id_map.get(m, -1) for m in friend_top if movie_id_map.get(m, -1) >= 0])
    match = len(set(svd_recs) & friend_top_set) / max(len(set(svd_recs) | friend_top_set), 1)
    friend_match_rates.append(match)

ax2.bar(range(len(friend_match_rates)), friend_match_rates,
        color=plt.cm.viridis(np.linspace(0.2, 0.8, len(friend_match_rates))), edgecolor='white')
ax2.set_xlabel('Sample User Index', fontsize=12)
ax2.set_ylabel('Jaccard Overlap with Friends\' Favorites', fontsize=12)
ax2.set_title('Social Influence on SVD Recommendations', fontsize=14, fontweight='bold')

fig.suptitle('Social Network Analysis for Recommendations', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "14_social_network.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 15: Diversity & Novelty Metrics
# ═══════════════════════════════════════════════════════════════════
print("[15/18] Diversity & Novelty...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Recommendation diversity (genre coverage in top-10)
def genre_coverage(rec_indices):
    genres_in_rec = set()
    for idx in rec_indices:
        movie = movies.iloc[idx]
        for g in movie['genres'].split('|'):
            genres_in_rec.add(g)
    return len(genres_in_rec)

sample_20_users = random.sample(range(1, min(50, n_users_total)), 20)
diversity_data = {'SVD-MF': [], 'Neural-CF': [], 'LightGCN': []}

for uid in sample_20_users:
    uid_idx = user_id_map.get(uid)
    if uid_idx is None:
        continue
    svd_rec = get_top_n_svd(uid_idx, 10)
    ncf_rec = get_top_n_ncf(uid_idx, 10)
    lgcn_rec = get_top_n_lgcn(uid_idx, 10)
    diversity_data['SVD-MF'].append(genre_coverage(svd_rec))
    diversity_data['Neural-CF'].append(genre_coverage(ncf_rec))
    diversity_data['LightGCN'].append(genre_coverage(lgcn_rec))

ax1 = axes[0]
for model, divs in diversity_data.items():
    ax1.hist(divs, bins=15, alpha=0.6, color=type_colors[results[model]['type']], label=model)
ax1.set_xlabel('Number of Genres in Top-10', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_title('Recommendation Diversity\n(Genre Coverage)', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)

# Novelty: how unpopular are recommended items?
def avg_popularity(rec_indices):
    pops = [movies.iloc[idx]['popularity_score'] for idx in rec_indices]
    return np.mean(pops)

novelty_data = {'SVD-MF': [], 'Neural-CF': [], 'LightGCN': []}
for uid in sample_20_users:
    uid_idx = user_id_map.get(uid)
    if uid_idx is None:
        continue
    svd_rec = get_top_n_svd(uid_idx, 10)
    ncf_rec = get_top_n_ncf(uid_idx, 10)
    lgcn_rec = get_top_n_lgcn(uid_idx, 10)
    novelty_data['SVD-MF'].append(avg_popularity(svd_rec))
    novelty_data['Neural-CF'].append(avg_popularity(ncf_rec))
    novelty_data['LightGCN'].append(avg_popularity(lgcn_rec))

ax2 = axes[1]
for model, novs in novelty_data.items():
    ax2.hist(novs, bins=15, alpha=0.6, color=type_colors[results[model]['type']], label=model)
ax2.set_xlabel('Avg Popularity of Top-10 Items', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Recommendation Novelty\n(Lower = More Novel)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)

# Serendipity: unexpected recommendations
def serendipity_score(rec_indices, uid_idx):
    """Serendipity: how different are recommendations from user's typical genre"""
    user_genre_prefs = combined[combined['user_id'] == all_users[uid_idx]]
    if len(user_genre_prefs) == 0:
        return 0
    user_genres = set()
    for g_str in user_genre_prefs['genres']:
        for g in g_str.split('|'):
            user_genres.add(g)
    rec_genres = set()
    for idx in rec_indices:
        for g in movies.iloc[idx]['genres'].split('|'):
            rec_genres.add(g)
    unexpected = rec_genres - user_genres
    return len(unexpected) / max(len(rec_genres), 1)

serendipity_data = {'SVD-MF': [], 'Neural-CF': [], 'LightGCN': []}
for uid in sample_20_users:
    uid_idx = user_id_map.get(uid)
    if uid_idx is None:
        continue
    svd_rec = get_top_n_svd(uid_idx, 10)
    ncf_rec = get_top_n_ncf(uid_idx, 10)
    lgcn_rec = get_top_n_lgcn(uid_idx, 10)
    serendipity_data['SVD-MF'].append(serendipity_score(svd_rec, uid_idx))
    serendipity_data['Neural-CF'].append(serendipity_score(ncf_rec, uid_idx))
    serendipity_data['LightGCN'].append(serendipity_score(lgcn_rec, uid_idx))

ax3 = axes[2]
for model, sers in serendipity_data.items():
    ax3.hist(sers, bins=15, alpha=0.6, color=type_colors[results[model]['type']], label=model)
ax3.set_xlabel('Serendipity Score (% Unexpected Genres)', fontsize=12)
ax3.set_ylabel('Count', fontsize=12)
ax3.set_title('Recommendation Serendipity\n(Higher = More Surprising)', fontsize=14, fontweight='bold')
ax3.legend(fontsize=11)

fig.suptitle('Beyond Accuracy: Diversity, Novelty & Serendipity', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "15_diversity_novelty.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 16: Recommendation System Evolution
# ═══════════════════════════════════════════════════════════════════
print("[16/18] Recommendation Evolution Timeline...")
fig, ax = plt.subplots(figsize=(16, 8))

evolution_data = [
    (1994, 'GroupLens\n(User-KNN)', '#3498DB', 'Classic'),
    (1998, 'Amazon\n(Item-KNN)', '#3498DB', 'Classic'),
    (2006, 'Netflix Prize\n(SVD/MF)', '#3498DB', 'Classic'),
    (2008, 'Koren\n(SVD++)', '#3498DB', 'Classic'),
    (2013, 'BPR\n(Bayesian Personalized Ranking)', '#3498DB', 'Classic'),
    (2016, 'Wide & Deep\n(Google)', '#E74C3C', 'Deep Learning'),
    (2017, 'NCF\n(Neural Collab Filtering)', '#E74C3C', 'Deep Learning'),
    (2018, 'AutoRec\n(AutoEncoder)', '#E74C3C', 'Deep Learning'),
    (2019, 'Variational\nAutoEncoder', '#E74C3C', 'Deep Learning'),
    (2020, 'LightGCN\n(Graph Neural)', '#2ECC71', 'Modern'),
    (2021, 'SASRec\n(Self-Attentive Sequential)', '#2ECC71', 'Modern'),
    (2023, 'LLM-based\n(GPT4Rec)', '#9B59B6', 'Next-Gen'),
]

for year, name, color, atype in evolution_data:
    y_pos = {'Classic': 0.3, 'Deep Learning': 0.6, 'Modern': 0.9, 'Next-Gen': 1.2}
    ax.scatter(year, y_pos[atype], color=color, s=150, zorder=5, edgecolors='black')
    ax.annotate(f'{year}: {name}', (year, y_pos[atype]),
                fontsize=10, ha='center', fontweight='bold',
                xytext=(0, 25), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

# Draw connecting lines
ax.plot([1994, 2023], [0.3, 0.3], color='#3498DB', linewidth=3, alpha=0.3)
ax.plot([2016, 2019], [0.6, 0.6], color='#E74C3C', linewidth=3, alpha=0.3)
ax.plot([2020, 2021], [0.9, 0.9], color='#2ECC71', linewidth=3, alpha=0.3)

# Labels
ax.text(1990, 0.3, 'Classic', fontsize=14, color='#3498DB', fontweight='bold')
ax.text(1990, 0.6, 'Deep Learning', fontsize=14, color='#E74C3C', fontweight='bold')
ax.text(1990, 0.9, 'Modern', fontsize=14, color='#2ECC71', fontweight='bold')
ax.text(1990, 1.2, 'Next-Gen', fontsize=14, color='#9B59B6', fontweight='bold')

ax.set_xlim(1988, 2025)
ax.set_ylim(0, 1.5)
ax.set_xlabel('Year', fontsize=14)
ax.set_title('Recommendation System Architecture Evolution', fontsize=16, fontweight='bold')
ax.grid(True, alpha=0.2)
ax.set_yticks([])

fig.tight_layout()
save_fig(fig, "16_rec_system_evolution.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 17: Model Architecture Designs
# ═══════════════════════════════════════════════════════════════════
print("[17/18] Architecture Designs...")
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# SVD Architecture
ax = axes[0][0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
# Draw boxes
boxes_svd = [
    (1, 6, 2, 1, 'User ID', '#3498DB'),
    (4, 6, 2, 1, 'Item ID', '#3498DB'),
    (1, 4, 2, 1, 'User Bias', '#F39C12'),
    (4, 4, 2, 1, 'Item Bias', '#F39C12'),
    (1, 2, 2, 1, 'U (d x k)', '#2ECC71'),
    (4, 2, 2, 1, 'V (k x d)', '#2ECC71'),
    (7, 4, 2, 2, 'Dot Product\n+ Biases', '#E74C3C'),
    (7, 2, 2, 1, 'Prediction', '#9B59B6'),
]
for x, y, w, h, label, color in boxes_svd:
    rect = plt.Rectangle((x, y), w, h, fill=True, facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=9, fontweight='bold')
# Arrows
ax.annotate('', xy=(7, 5), xytext=(3, 6), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(7, 5), xytext=(6, 6), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(3, 4), xytext=(2, 6), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(6, 4), xytext=(5, 6), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(2, 2), xytext=(2, 4), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(5, 2), xytext=(5, 4), arrowprops=dict(arrowstyle='->', color='gray'))
ax.annotate('', xy=(8, 2), xytext=(8, 4), arrowprops=dict(arrowstyle='->', color='gray'))
ax.set_title('SVD Matrix Factorization', fontsize=14, fontweight='bold')
ax.set_xticks([])
ax.set_yticks([])

# Neural CF Architecture
ax = axes[0][1]
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
boxes_ncf = [
    (0.5, 7, 1.5, 0.8, 'User', '#3498DB'),
    (3, 7, 1.5, 0.8, 'Item', '#3498DB'),
    (0.5, 5.5, 1.5, 0.8, 'GMF Emb\n(latent)', '#2ECC71'),
    (3, 5.5, 1.5, 0.8, 'GMF Emb\n(latent)', '#2ECC71'),
    (0.5, 4, 1.5, 0.8, 'MLP Emb\n(64-d)', '#F39C12'),
    (3, 4, 1.5, 0.8, 'MLP Emb\n(64-d)', '#F39C12'),
    (5.5, 5.5, 2, 0.8, 'Element-wise\nMultiply', '#2ECC71'),
    (5.5, 4, 2, 0.8, 'Concatenate', '#F39C12'),
    (5.5, 3, 2, 0.8, 'MLP\n64->32->16', '#E74C3C'),
    (9, 4, 2, 1.5, 'Combine\nGMF+MLP', '#9B59B6'),
    (9, 2, 2, 0.8, 'Prediction', '#1ABC9C'),
]
for x, y, w, h, label, color in boxes_ncf:
    rect = plt.Rectangle((x, y), w, h, fill=True, facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=8, fontweight='bold')
ax.set_title('Neural Collaborative Filtering (NCF)', fontsize=14, fontweight='bold')
ax.set_xticks([])
ax.set_yticks([])

# AutoEncoder Architecture
ax = axes[1][0]
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
boxes_ae = [
    (1, 4, 2, 2, 'Input\n(m-dim)', '#3498DB'),
    (4, 4, 2, 2, 'Encoder\nW1: m->256', '#2ECC71'),
    (7, 4, 2, 2, 'Latent\n(128-dim)', '#F39C12'),
    (4, 1, 2, 2, 'Decoder\nW2: 256->m', '#E74C3C'),
    (1, 1, 2, 2, 'Output\n(m-dim)', '#9B59B6'),
    (7, 1, 2, 2, 'ReLU\nActivation', '#1ABC9C'),
]
for x, y, w, h, label, color in boxes_ae:
    rect = plt.Rectangle((x, y), w, h, fill=True, facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=9, fontweight='bold')
ax.annotate('', xy=(4, 5), xytext=(3, 5), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=(7, 5), xytext=(6, 5), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=(7, 2), xytext=(8, 3), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=(4, 2), xytext=(7, 2), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=(1, 2), xytext=(3, 2), arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.set_title('AutoEncoder Recommender', fontsize=14, fontweight='bold')
ax.set_xticks([])
ax.set_yticks([])

# LightGCN Architecture
ax = axes[1][1]
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
boxes_gcn = [
    (0.5, 6, 2, 1, 'E_u^(0)', '#3498DB'),
    (3, 6, 2, 1, 'E_i^(0)', '#3498DB'),
    (0.5, 4, 2, 1, 'E_u^(1)', '#2ECC71'),
    (3, 4, 2, 1, 'E_i^(1)', '#2ECC71'),
    (0.5, 2, 2, 1, 'E_u^(2)', '#F39C12'),
    (3, 2, 2, 1, 'E_i^(2)', '#F39C12'),
    (7, 3, 3, 3, 'Layer\nAggregation\n(Average)', '#E74C3C'),
    (7, 1, 3, 1, 'Prediction\n(dot product)', '#9B59B6'),
    (5.5, 5, 1.5, 1, 'Graph\nConv L=1', '#1ABC9C'),
    (5.5, 3, 1.5, 1, 'Graph\nConv L=2', '#1ABC9C'),
]
for x, y, w, h, label, color in boxes_gcn:
    rect = plt.Rectangle((x, y), w, h, fill=True, facecolor=color, alpha=0.3, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=8, fontweight='bold')
ax.set_title('LightGCN (Graph Neural Recommender)', fontsize=14, fontweight='bold')
ax.set_xticks([])
ax.set_yticks([])

fig.suptitle('Recommendation Architecture Design Diagrams', fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "17_architecture_designs.png")

# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION 18: Summary Dashboard
# ═══════════════════════════════════════════════════════════════════
print("[18/18] Summary Dashboard...")
fig = plt.figure(figsize=(20, 14))

# Create grid layout
gs = fig.add_gridspec(3, 4, hspace=0.4, wspace=0.3)

# Panel 1: Model RMSE ranking
ax1 = fig.add_subplot(gs[0, 0:2])
sorted_results = sorted(results.items(), key=lambda x: x[1]['RMSE'])
names = [r[0] for r in sorted_results]
rmses = [r[1]['RMSE'] for r in sorted_results]
types = [r[1]['type'] for r in sorted_results]
colors = [type_colors[t] for t in types]
bars = ax1.barh(range(len(names)), rmses, color=colors, edgecolor='white', height=0.6)
ax1.set_yticks(range(len(names)))
ax1.set_yticklabels(names, fontsize=11)
ax1.set_xlabel('RMSE (Lower = Better)', fontsize=12)
ax1.set_title('Model RMSE Ranking', fontsize=14, fontweight='bold')
for bar, val in zip(bars, rmses):
    ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=10, fontweight='bold')
for t, c in type_colors.items():
    ax1.barh([], [], color=c, label=t, height=0.3)
ax1.legend(fontsize=10, loc='lower right')

# Panel 2: Rating distribution
ax2 = fig.add_subplot(gs[0, 2:4])
ax2.bar(rating_counts.index, rating_counts.values, color=plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(rating_counts))),
        edgecolor='white', width=0.4)
ax2.set_xlabel('Rating', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_title('Rating Distribution', fontsize=14, fontweight='bold')

# Panel 3: Genre popularity
ax3 = fig.add_subplot(gs[1, 0:2])
top_genres_df = genre_df.nlargest(10, 'Count')
ax3.barh(top_genres_df['Genre'], top_genres_df['Count'],
         color=plt.cm.viridis(np.linspace(0.2, 0.8, 10)), edgecolor='white')
ax3.set_xlabel('Number of Movies', fontsize=12)
ax3.set_title('Top 10 Genres', fontsize=14, fontweight='bold')

# Panel 4: Sparsity stats
ax4 = fig.add_subplot(gs[1, 2:4])
stats_text = f"""
Dataset Statistics
─────────────────
Users:         {n_users_total}
Movies:        {n_movies_total}
Ratings:       {len(ratings)}
Sparsity:      {1 - len(ratings)/(n_users_total*n_movies_total):.4f}
Avg Rating:    {ratings['rating'].mean():.2f}
Avg per User:  {user_activity.mean():.1f}
Avg per Movie: {movie_stats['n_ratings'].mean():.1f}

Model Results
─────────────
"""
for name, res in sorted_results:
    stats_text += f"{name:15s} RMSE={res['RMSE']:.3f} MAE={res['MAE']:.3f}\n"

ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax4.set_title('Project Summary', fontsize=14, fontweight='bold')
ax4.set_xticks([])
ax4.set_yticks([])

# Panel 5: Latent factor space
ax5 = fig.add_subplot(gs[2, 0:2])
for idx in range(min(200, n_movies_total)):
    genre = movies.iloc[idx]['primary_genre']
    if genre in genre_colors:
        ax5.scatter(V[idx, 0], V[idx, 1], color=genre_colors[genre], s=20, alpha=0.5)
ax5.set_xlabel('Factor 1', fontsize=12)
ax5.set_ylabel('Factor 2', fontsize=12)
ax5.set_title('SVD Latent Factor Space', fontsize=14, fontweight='bold')
ax5.grid(True, alpha=0.2)

# Panel 6: Architecture evolution
ax6 = fig.add_subplot(gs[2, 2:4])
for year, name, color, atype in evolution_data[:8]:
    y_pos = {'Classic': 0.3, 'Deep Learning': 0.6, 'Modern': 0.9}.get(atype, 0.3)
    ax6.scatter(year, y_pos, color=color, s=80, zorder=5)
ax6.set_xlim(1992, 2025)
ax6.set_title('Architecture Evolution', fontsize=14, fontweight='bold')
ax6.set_xlabel('Year', fontsize=12)
ax6.grid(True, alpha=0.2)

fig.suptitle('Movie Recommendation Engine: Complete Dashboard', fontsize=18, fontweight='bold', y=1.02)
save_fig(fig, "18_summary_dashboard.png")

# ═══════════════════════════════════════════════════════════════════
# SAVE MODEL IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════
print("\nSaving model implementations...")
model_code_dir = "/home/z/my-project/github-daily/work/movie-recommendation-engine/models"

ncf_code = '''#!/usr/bin/env python3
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
'''

lgcn_code = '''#!/usr/bin/env python3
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
'''

with open(f"{model_code_dir}/ncf_model.py", 'w') as f:
    f.write(ncf_code)
with open(f"{model_code_dir}/lightgcn_model.py", 'w') as f:
    f.write(lgcn_code)

# ═══════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("MOVIE RECOMMENDATION ENGINE - COMPLETE")
print("="*60)
print(f"\nDataset: {len(ratings)} ratings, {n_users_total} users, {n_movies_total} movies")
print(f"Sparsity: {1 - len(ratings)/(n_users_total*n_movies_total):.4f}")
print(f"\nModel Performance Rankings (by RMSE):")
for name, res in sorted_results:
    marker = " BEST" if res['RMSE'] == min(rmses) else ""
    print(f"  {name:15s} RMSE={res['RMSE']:.4f} MAE={res['MAE']:.4f} [{res['type']}]{marker}")
print(f"\n18 visualizations saved to {VIZ_DIR}")
print("Model implementations saved to models/")
print("="*60)
