# Project Title

**Movie Recommender Using Collaborative Filtering (SVD Matrix Factorization)**

# Brief Problem Statement

Streaming-style catalogs contain far more items than any one user can browse. This project builds a **collaborative-filtering movie recommendation engine** that predicts unobserved user–movie ratings and produces top-*N* personalized movie suggestions from historical rating behavior.

The analysis uses the MovieLens data packaged in `Movie_Ratings.xlsx` (sheets: `movies`, `users`, `ratings`, `citation`) and applies **TruncatedSVD matrix factorization** to a sparse user–item rating matrix. It also demonstrates a **cold-start path** for a new user by projecting a small set of provided ratings onto the learned item latent factors.

# Summary of Findings

- **Data loaded (saved run):** 1,682 movies, 943 users, 100,000 ratings (mean rating 3.53 on a 1–5 scale), plus a citation sheet. `movies.Genre` has 252 missing values (metadata only); `users` and `ratings` key columns have no missing values.
- **Rating behavior:** ratings skew toward 3–4 (1=6,110, 2=11,370, 3=27,145, 4=34,174, 5=21,201). Ratings per user: mean 106.0, median 65, max 737. Ratings per movie: mean 59.5, median 27, max 583.
- **Cleaning/validation:** 0 duplicate rating rows and 0 out-of-range ratings (outside 1–5).
- **Matrix:** user–item matrix shape 943 users x 1,682 movies; observed density 6.30% (sparsity 93.70%). Missing cells were filled with row/user mean (global-mean fallback) for factorization.
- **Split/model:** stratified 80/20 rating split (80,000 train / 20,000 test; random_state=42). Train/test matrices aligned to 1,652 train movie columns. TruncatedSVD with 50 latent factors explained **39.03%** variance (top 50 components) and reconstructed predictions clipped to [1, 5].
- **Evaluation (held-out):** 19,967 test ratings evaluated (33 excluded because those movies were not in train columns). **RMSE = 1.1297**, **MAE = 0.9005**.
- **Recommendations:** top-10 lists generated for existing users (demo users 1, 5, 10) and for a cold-start new user via least-squares projection.
- **Caveat:** the notebook prints `Factors needed for 90% variance: 1`, which is inconsistent with 39.03% explained variance at 50 factors and should be treated as a calculation/display artifact (90% not reached).

# Detailed Model Findings

## Dataset Profile

| Item | Value (saved run) |
| --- | --- |
| Source workbook | `Movie_Ratings.xlsx` (`movies`, `users`, `ratings`, `citation`) |
| Movies | 1,682 |
| Users | 943 |
| Ratings | 100,000 |
| Rating scale / mean | 1–5 / 3.53 |
| Missing values | `movies.Genre` 252; others 0 (key columns) |
| Duplicate rating rows | 0 |
| Out-of-range ratings | 0 |

## Rating Distribution and Activity

| Metric | Value |
| --- | ---: |
| Rating count = 1 | 6,110 |
| Rating count = 2 | 11,370 |
| Rating count = 3 | 27,145 |
| Rating count = 4 | 34,174 |
| Rating count = 5 | 21,201 |
| Ratings per user (mean / median / max) | 106.0 / 65 / 737 |
| Ratings per movie (mean / median / max) | 59.5 / 27 / 583 |

## Matrix, Split, and Model

| Step | Result (saved run) |
| --- | --- |
| User–item matrix | 943 x 1,682; observed density 6.30% (sparsity 93.70%) |
| Missing-cell handling | Filled with row/user mean, then global mean fallback; no NaNs after fill |
| Train/test split | 80,000 / 20,000 ratings (stratified by rating, random_state=42) |
| Aligned matrices | Train 943 x 1,652; Test 943 x 1,652 (30 movies absent from train columns) |
| Factorization | TruncatedSVD, `n_components=50`, random_state=42, fit on user-mean-centered train matrix |
| Explained variance (top 50) | 39.03% |
| Reconstructed predictions | Clipped to [1.00, 5.00] |

## Evaluation (Held-Out Test Ratings)

| Metric | Value |
| --- | ---: |
| Test ratings evaluated | 19,967 |
| Test ratings excluded (movie not in train columns) | 33 |
| Test users not in train matrix | 0 |
| RMSE | 1.1297 |
| MAE | 0.9005 |

Interpretation: on average, predictions are off by about 0.90 rating points (MAE), with larger errors penalized in RMSE (1.13). This is a single-split baseline, not a tuned/cross-validated benchmark.

## Recommendation Examples (saved output)

### Existing users (`recommend_for_user`)

The function scores movies in the train matrix for a user, excludes movies the user already rated, and returns top-N predicted ratings.

| Demo user | Top recommendations (examples) | Predicted rating |
| --- | --- | ---: |
| 1 | Craft, The (1996) | 5.00 |
| 1 | Streetcar Named Desire, A (1951) | 5.00 |
| 1 | Sleepers (1996) | 4.96 |
| 5 | Cook the Thief His Wife & Her Lover, The (1989) | 4.91 |
| 5 | Lost Highway (1997) | 4.86 |
| 5 | Lost World: Jurassic Park, The (1997) | 4.85 |
| 10 | Days of Thunder (1990) | 4.81 |
| 10 | Leave It to Beaver (1997) | 4.70 |
| 10 | To Kill a Mockingbird (1962) | 4.68 |

(Full top-10 lists for users 1, 5, and 10 are in the notebook output.)

### Cold-start new user (`recommend_for_new_user`)

The function projects a new user's partial rating vector onto learned item latent factors using least squares, then scores unrated movies.

Input ratings: Toy Story (1995)=5, GoldenEye (1995)=4, Fargo (1996)=5, Air Force One (1997)=3.

Top recommendations (saved): Full Monty, The (4.34), George of the Jungle (4.34), Bound (4.33), Raising Arizona (4.33), Forrest Gump (4.33), Godfather, The (4.32), Sting, The (4.32), Jungle2Jungle (4.32), Lone Star (4.31), This Is Spinal Tap (4.31).

## Validation Note

All metrics and examples are grounded in saved notebook outputs. Caveats:
- **Single 80/20 stratified split**; no cross-validation or hyperparameter sweep.
- **Train/test matrix alignment** reduced movie columns from 1,682 to 1,652; 33 held-out ratings were excluded because their movies were not in train columns.
- **Simple baseline model:** TruncatedSVD on mean-filled/centered ratings (no user/item bias terms, no regularized MF/ALS/SVD++). The 93.70% sparsity means most entries are imputed before factorization.
- **The "Factors needed for 90% variance: 1" line is an artifact** (90% variance was not reached; explained variance is 39.03% at 50 factors).
- **No ranking-quality evaluation** (Precision@K/Recall@K/NDCG), diversity/novelty analysis, or separate cold-start benchmark.

# Repository Contents

- `analysis.ipynb` - documented end-to-end notebook (load, EDA, cleaning, matrix build, split, SVD, evaluation, existing-user and cold-start recommendations, visualizations) with saved outputs.
- `Movie_Ratings.xlsx` - MovieLens workbook (`movies`, `users`, `ratings`, `citation` sheets).
- `README.md` - project overview and saved-run findings.

## Run

Open `analysis.ipynb` in Jupyter with `Movie_Ratings.xlsx` in the same directory and run cells sequentially.

Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`, `scikit-learn`.

# Conclusion

The notebook delivers a working collaborative-filtering baseline: it factorizes a sparse 943x1,682 MovieLens rating matrix with TruncatedSVD (50 factors) and produces personalized top-N recommendations for both existing and new users. On the saved 80/20 hold-out split, the reconstructed model achieves **RMSE 1.1297 / MAE 0.9005** over 19,967 evaluated ratings. The next practical improvements are bias-aware matrix factorization, cross-validated tuning, ranking metrics (Precision@K/NDCG), and explicit handling/evaluation of unseen-movie and cold-start cases.
