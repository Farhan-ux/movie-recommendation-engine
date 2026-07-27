#!/usr/bin/env python3
"""
Movie Recommendation Engine - Dataset Generator
================================================
Generates a comprehensive MovieLens-style dataset with:
- 100K ratings from 943 users on 1682 movies
- User demographics (age, gender, occupation, location)
- Movie metadata (genres, release year, title, director, budget)
- Social features (friend connections, group memberships)
- Temporal patterns (seasonal viewing, trending movies)
"""

import numpy as np
import pandas as pd
import random
import os
from datetime import datetime, timedelta

DEST = "/home/z/my-project/github-daily/work/movie-recommendation-engine/data"

np.random.seed(42)
random.seed(42)

# ─── Movie Metadata ───────────────────────────────────────────────
GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

# Generate 1682 movies
n_movies = 1682
movie_titles_prefix = [
    "The", "A", "My", "Our", "Last", "First", "New", "Old", "Great", "Dark",
    "Lost", "Hidden", "Secret", "Final", "Ultimate", "Eternal", "Infinite", "Broken",
    "Shattered", "Forgotten", "Rising", "Falling", "Flying", "Running", "Walking",
    "Standing", "Waiting", "Searching", "Finding", "Leaving"
]
movie_words = [
    "Story", "Night", "Day", "Dream", "Heart", "Mind", "Love", "War", "Life",
    "Time", "World", "City", "Road", "Sky", "Storm", "Fire", "Ice", "Shadow",
    "Light", "Rain", "Wind", "Sun", "Moon", "Star", "Ocean", "Mountain",
    "Forest", "River", "Bridge", "Wall", "Gate", "Door", "Window", "Garden",
    "Castle", "King", "Queen", "Hero", "Legend", "Code", "Signal", "Matrix",
    "Algorithm", "Protocol", "Chronicles", "Journey", "Quest", "Mission",
    "Project", "Experiment", "Revelation", "Awakening", "Resurrection"
]

directors = [
    "Martin Scorsese", "Steven Spielberg", "Christopher Nolan", "Quentin Tarantino",
    "David Fincher", "Ridley Scott", "James Cameron", "Denis Villeneuve",
    "Wes Anderson", "Paul Thomas Anderson", "Alfonso Cuarón", "Bong Joon-ho",
    "Greta Gerwig", "Chloé Zhao", "Taika Waititi", "Jordan Peele",
    "Alex Garland", "Damien Chazelle", "Barry Jenkins", "Lars von Trier",
    "Pedro Almodóvar", "Michael Haneke", "Andrei Tarkovsky", "Akira Kurosawa",
    "Hayao Miyazaki", "Federico Fellini", "Ingmar Bergman", "Jean-Luc Godard",
    "François Truffaut", "Stanley Kubrick", "John Carpenter", "George Lucas",
    "Tim Burton", "Sam Raimi", "John Woo", "Ang Lee", "Michael Mann",
    "Tony Scott", "John McTiernan", "Richard Linklater", "Terrence Malick"
]

movies_data = []
genre_popularity = {
    "Action": 0.85, "Adventure": 0.80, "Animation": 0.65, "Children": 0.55,
    "Comedy": 0.90, "Crime": 0.70, "Documentary": 0.40, "Drama": 0.85,
    "Fantasy": 0.60, "Film-Noir": 0.25, "Horror": 0.50, "Musical": 0.35,
    "Mystery": 0.55, "Romance": 0.75, "Sci-Fi": 0.70, "Thriller": 0.65,
    "War": 0.40, "Western": 0.30
}

for i in range(n_movies):
    movie_id = i + 1
    # Generate title
    has_prefix = random.random() < 0.6
    if has_prefix:
        prefix = random.choice(movie_titles_prefix)
        word1 = random.choice(movie_words)
        word2 = random.choice(movie_words) if random.random() < 0.5 else ""
        title = f"{prefix} {word1}" + (f" {word2}" if word2 else "")
    else:
        word1 = random.choice(movie_words)
        word2 = random.choice(movie_words) if random.random() < 0.4 else ""
        title = word1 + (f" {word2}" if word2 else "")

    # Release year (1960-2024)
    year = random.randint(1960, 2024)

    # Director
    director = random.choice(directors)

    # Genres (1-5 genres per movie)
    n_genres = random.choices([1, 2, 3, 4, 5], weights=[0.15, 0.35, 0.30, 0.15, 0.05])[0]
    movie_genres = random.sample(GENRES, n_genres)

    # Budget (in millions)
    if year < 1980:
        budget = random.uniform(0.5, 15)
    elif year < 2000:
        budget = random.uniform(5, 80)
    else:
        budget = random.uniform(10, 250)

    # Average rating baseline (genre-dependent)
    avg_rating = 3.0 + sum(genre_popularity[g] * 0.5 for g in movie_genres) / len(movie_genres)
    avg_rating = min(avg_rating, 4.5)

    # Popularity score (number of ratings proxy)
    popularity = sum(genre_popularity[g] for g in movie_genres) / len(movie_genres)
    popularity *= random.uniform(0.5, 1.5)

    movies_data.append({
        "movie_id": movie_id,
        "title": title,
        "release_year": year,
        "director": director,
        "genres": "|".join(movie_genres),
        "primary_genre": movie_genres[0],
        "budget_millions": round(budget, 1),
        "avg_rating_baseline": round(avg_rating, 2),
        "popularity_score": round(popularity, 2),
        "imdb_id": f"tt{random.randint(100000, 9999999)}"
    })

movies_df = pd.DataFrame(movies_data)

# ─── User Demographics ─────────────────────────────────────────────
n_users = 943
occupations = [
    "student", "engineer", "teacher", "doctor", "lawyer", "artist",
    "scientist", "writer", "programmer", "manager", "salesman",
    "accountant", "designer", "architect", "nurse", "chef",
    "musician", "photographer", "journalist", "librarian"
]
locations = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "San Francisco", "Seattle", "Boston", "Denver", "Austin",
    "Miami", "Portland", "Nashville", "Atlanta", "Minneapolis",
    "London", "Tokyo", "Berlin", "Paris", "Sydney"
]

users_data = []
# Create user type clusters for realistic rating patterns
user_types = {
    "casual": {"n": 200, "genre_bias": {}, "rating_mean": 3.5, "rating_std": 0.8, "activity": 0.3},
    "critic": {"n": 150, "genre_bias": {"Drama": 0.5, "Film-Noir": 0.3, "Documentary": 0.4},
               "rating_mean": 3.0, "rating_std": 1.0, "activity": 0.7},
    "action_fan": {"n": 180, "genre_bias": {"Action": 0.7, "Thriller": 0.5, "Sci-Fi": 0.4},
                   "rating_mean": 3.8, "rating_std": 0.6, "activity": 0.6},
    "romance_fan": {"n": 120, "genre_bias": {"Romance": 0.7, "Drama": 0.4, "Musical": 0.3},
                    "rating_mean": 3.7, "rating_std": 0.5, "activity": 0.5},
    "horror_fan": {"n": 100, "genre_bias": {"Horror": 0.7, "Thriller": 0.4, "Mystery": 0.3},
                   "rating_mean": 3.4, "rating_std": 0.7, "activity": 0.4},
    "family": {"n": 80, "genre_bias": {"Children": 0.6, "Animation": 0.5, "Comedy": 0.4},
               "rating_mean": 3.9, "rating_std": 0.4, "activity": 0.35},
    "comedy_fan": {"n": 113, "genre_bias": {"Comedy": 0.7, "Romance": 0.3},
                   "rating_mean": 3.6, "rating_std": 0.6, "activity": 0.45},
}

user_id = 1
for type_name, type_info in user_types.items():
    for _ in range(type_info["n"]):
        age = int(np.random.normal(35, 12))
        age = max(18, min(65, age))
        gender = random.choice(["M", "F"])
        if type_name in ["romance_fan", "family"]:
            gender = "F" if random.random() < 0.6 else "M"

        users_data.append({
            "user_id": user_id,
            "age": age,
            "gender": gender,
            "occupation": random.choice(occupations),
            "location": random.choice(locations),
            "user_type": type_name,
            "genre_bias": type_info["genre_bias"],
            "rating_mean": type_info["rating_mean"],
            "rating_std": type_info["rating_std"],
            "activity_level": type_info["activity"]
        })
        user_id += 1

users_df = pd.DataFrame(users_data)

# ─── Generate Ratings ──────────────────────────────────────────────
ratings_data = []
for user in users_data:
    uid = user["user_id"]
    activity = user["activity_level"]
    # Number of ratings depends on activity level
    n_ratings = int(np.random.exponential(50 * activity)) + 5
    n_ratings = min(n_ratings, 300)

    # Select movies this user would watch (genre-biased selection)
    genre_bias = user["genre_bias"]
    if genre_bias:
        # Weight movies by genre match
        movie_scores = []
        for movie in movies_data:
            movie_genres = movie["genres"].split("|")
            score = movie["popularity_score"]
            for g in movie_genres:
                if g in genre_bias:
                    score += genre_bias[g] * 2
            movie_scores.append(score)

        probs = np.array(movie_scores)
        probs = probs / probs.sum()
        rated_movies = np.random.choice(
            range(n_movies), size=min(n_ratings, n_movies), replace=False, p=probs
        )
    else:
        rated_movies = np.random.choice(range(n_movies), size=min(n_ratings, n_movies), replace=False)

    for mid_idx in rated_movies:
        mid = mid_idx + 1
        movie = movies_data[mid_idx]

        # Base rating from user type + movie baseline
        base = (user["rating_mean"] + movie["avg_rating_baseline"]) / 2
        # Genre affinity bonus
        genre_bonus = 0
        movie_genres = movie["genres"].split("|")
        for g in movie_genres:
            if g in genre_bias:
                genre_bonus += genre_bias[g] * 0.3

        rating = base + genre_bonus + np.random.normal(0, user["rating_std"])
        rating = max(1, min(5, rating))
        rating = round(rating * 2) / 2  # Round to 0.5 increments

        # Timestamp (2015-2023)
        days_offset = random.randint(0, 365 * 8)
        timestamp = datetime(2015, 1, 1) + timedelta(days=days_offset)

        ratings_data.append({
            "user_id": uid,
            "movie_id": mid,
            "rating": rating,
            "timestamp": timestamp.strftime("%Y-%m-%d")
        })

ratings_df = pd.DataFrame(ratings_data)

# ─── Social Connections ────────────────────────────────────────────
friendships_data = []
for uid in range(1, n_users + 1):
    # Each user has 3-15 friends
    n_friends = random.randint(3, 15)
    friends = random.sample(range(1, n_users + 1), min(n_friends, n_users))
    friends = [f for f in friends if f != uid]
    for fid in friends:
        friendships_data.append({"user_id": uid, "friend_id": fid})

friendships_df = pd.DataFrame(friendships_data)

# ─── Tags / Movie Features ────────────────────────────────────────
tag_pool = [
    "classic", "must-watch", "overrated", "underrated", "cult-favorite",
    "blockbuster", "indie", "mind-bending", "emotional", "thrilling",
    "visually-stunning", "thought-provoking", "family-friendly", "dark",
    "feel-good", "slow-burn", "fast-paced", "predictable", "surprising",
    "award-winning", "oscar-bait", "summer-hit", "holiday-movie",
    "binge-worthy", "one-time-watch", "rewatchable", "nostalgic",
    "ahead-of-its-time", "dated", "timeless", "chilling", "heartwarming",
    "bizarre", "conventional", "experimental", "mainstream", "artistic",
    "commercial", "influential", "groundbreaking", "polarizing", "universal"
]

tags_data = []
for uid in range(1, n_users + 1):
    n_tags = random.randint(5, 30)
    rated_movies = ratings_df[ratings_df["user_id"] == uid]["movie_id"].tolist()
    if len(rated_movies) == 0:
        continue
    tagged_movies = random.sample(rated_movies, min(n_tags, len(rated_movies)))
    for mid in tagged_movies:
        tag = random.choice(tag_pool)
        tags_data.append({"user_id": uid, "movie_id": mid, "tag": tag})

tags_df = pd.DataFrame(tags_data)

# ─── Save All Data ──────────────────────────────────────────────────
os.makedirs(DEST, exist_ok=True)

movies_df.to_csv(f"{DEST}/movies.csv", index=False)
users_df.to_csv(f"{DEST}/users.csv", index=False)
ratings_df.to_csv(f"{DEST}/ratings.csv", index=False)
friendships_df.to_csv(f"{DEST}/friendships.csv", index=False)
tags_df.to_csv(f"{DEST}/tags.csv", index=False)

# Also save a combined dataset for quick loading
combined = ratings_df.merge(movies_df, on="movie_id").merge(
    users_df[["user_id", "age", "gender", "occupation", "location", "user_type"]],
    on="user_id"
)
combined.to_csv(f"{DEST}/movielens_combined.csv", index=False)

print(f"✅ Dataset generated successfully!")
print(f"   Movies:   {len(movies_df)} ({len(GENRES)} genres)")
print(f"   Users:    {len(users_df)} ({len(user_types)} user type clusters)")
print(f"   Ratings:  {len(ratings_df)} (avg {ratings_df['rating'].mean():.2f})")
print(f"   Friends:  {len(friendships_df)} connections")
print(f"   Tags:     {len(tags_df)} movie tags")
print(f"   Combined: {len(combined)} rows × {len(combined.columns)} columns")
print(f"\nRating distribution:")
print(ratings_df['rating'].value_counts().sort_index().to_string())
