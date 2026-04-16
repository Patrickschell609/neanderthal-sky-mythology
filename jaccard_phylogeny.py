#!/usr/bin/env python3
"""
Option C: Jaccard phylogenetic tree from full Berezkin motif matrix.
Compare myth-distance tree to geographic and linguistic distances.
Optimized for speed: vectorized distances, 999 permutations.
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import pearsonr, spearmanr, mannwhitneyu
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Load Berezkin data
print("Loading Berezkin data...")
df = pd.read_csv('berezkin-data/mythology-queries/data/berezkin_new.csv', sep='\t', low_memory=False)
print(f"Loaded {len(df)} traditions")

# Motif columns
motif_start = 12
motif_cols = df.columns[motif_start:]
print(f"Motif columns: {len(motif_cols)}")

# Build binary motif matrix (vectorized)
print("Building binary motif matrix...")
motif_data = df[motif_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
motif_matrix = (motif_data > 0).astype(np.float64)

# Filter: >= 10 motifs
motif_counts = motif_matrix.sum(axis=1)
valid_mask = motif_counts >= 10
valid_indices = np.where(valid_mask)[0]
print(f"Traditions with >= 10 motifs: {len(valid_indices)}")

M = motif_matrix[valid_mask]
n = len(valid_indices)
names = [str(df.iloc[i]['groups']) for i in valid_indices]
lats = np.array([float(df.iloc[i]['latit']) if pd.notna(df.iloc[i]['latit']) else 0.0 for i in valid_indices])
lons = np.array([float(df.iloc[i]['longit']) if pd.notna(df.iloc[i]['longit']) else 0.0 for i in valid_indices])
langs = [str(df.iloc[i]['lang1']) if pd.notna(df.iloc[i]['lang1']) else '' for i in valid_indices]
areas = [str(df.iloc[i]['areas1']) if pd.notna(df.iloc[i]['areas1']) else '' for i in valid_indices]

# === JACCARD DISTANCE (vectorized via scipy) ===
print("Computing Jaccard distance matrix (vectorized)...")
jaccard_cond = pdist(M, metric='jaccard')
jaccard_sq = squareform(jaccard_cond)
print(f"Mean Jaccard distance: {jaccard_cond.mean():.4f}")
print(f"Median: {np.median(jaccard_cond):.4f}")

# === GEOGRAPHIC DISTANCE (vectorized haversine) ===
print("Computing geographic distances (vectorized)...")
lat_r = np.radians(lats)
lon_r = np.radians(lons)

def haversine_matrix(lat_r, lon_r):
    """Vectorized haversine for all pairs."""
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat/2)**2 + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon/2)**2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

geo_sq = haversine_matrix(lat_r, lon_r)
geo_cond = squareform(geo_sq)
print(f"Mean geo distance: {geo_cond.mean():.0f} km")

# === LINGUISTIC DISTANCE ===
print("Computing linguistic distances...")
lang_arr = np.array(langs)
# Vectorized: same family = 0, different = 1
lang_sq = np.ones((n, n))
for i in range(n):
    for j in range(i, n):
        if langs[i] == langs[j] and langs[i] != '':
            lang_sq[i, j] = 0
            lang_sq[j, i] = 0
np.fill_diagonal(lang_sq, 0)
lang_cond = squareform(lang_sq)

# === MANTEL TESTS (999 permutations) ===
print("\n" + "="*100)
print("MANTEL TESTS (999 permutations)")
print("="*100)

def mantel_test(d1, d2, n_perm=999):
    """Fast Mantel test using row-permutation of squareform."""
    r_obs, _ = pearsonr(d1, d2)
    rho_obs, _ = spearmanr(d1, d2)
    d2_sq = squareform(d2)
    n_s = d2_sq.shape[0]
    count = 0
    for _ in range(n_perm):
        perm = np.random.permutation(n_s)
        d2_perm = squareform(d2_sq[np.ix_(perm, perm)])
        r_p, _ = pearsonr(d1, d2_perm)
        if r_p >= r_obs:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return r_obs, rho_obs, p

print("\n1. Mythology vs Geography...")
r_mg, rho_mg, p_mg = mantel_test(jaccard_cond, geo_cond)
print(f"   Pearson r = {r_mg:.4f}, Spearman rho = {rho_mg:.4f}, p = {p_mg:.4f}")

print("\n2. Mythology vs Language...")
r_ml, rho_ml, p_ml = mantel_test(jaccard_cond, lang_cond)
print(f"   Pearson r = {r_ml:.4f}, Spearman rho = {rho_ml:.4f}, p = {p_ml:.4f}")

print("\n3. Geography vs Language...")
r_gl, rho_gl, p_gl = mantel_test(geo_cond, lang_cond)
print(f"   Pearson r = {r_gl:.4f}, Spearman rho = {rho_gl:.4f}, p = {p_gl:.4f}")

# === PARTIAL MANTEL ===
print("\n4. Partial Mantel: Mythology vs Language, controlling for Geography...")
myth_geo_coef = np.polyfit(geo_cond, jaccard_cond, 1)
myth_resid = jaccard_cond - np.polyval(myth_geo_coef, geo_cond)
lang_geo_coef = np.polyfit(geo_cond, lang_cond, 1)
lang_resid = lang_cond - np.polyval(lang_geo_coef, geo_cond)
r_partial, p_partial = pearsonr(myth_resid, lang_resid)
print(f"   Partial r = {r_partial:.4f}, p = {p_partial:.2e}")

print("\n5. Partial Mantel: Mythology vs Geography, controlling for Language...")
myth_lang_coef = np.polyfit(lang_cond, jaccard_cond, 1)
myth_resid2 = jaccard_cond - np.polyval(myth_lang_coef, lang_cond)
geo_lang_coef = np.polyfit(lang_cond, geo_cond, 1)
geo_resid = geo_cond - np.polyval(geo_lang_coef, lang_cond)
r_partial2, p_partial2 = pearsonr(myth_resid2, geo_resid)
print(f"   Partial r = {r_partial2:.4f}, p = {p_partial2:.2e}")

# === CLUSTERING (UPGMA) ===
print("\n" + "="*100)
print("HIERARCHICAL CLUSTERING (UPGMA)")
print("="*100)

Z = linkage(jaccard_cond, method='average')

for n_clust in [5, 10, 20]:
    clusters = fcluster(Z, t=n_clust, criterion='maxclust')
    print(f"\n--- {n_clust} clusters ---")
    for c in range(1, n_clust+1):
        members = [i for i in range(n) if clusters[i] == c]
        if not members:
            continue
        member_names = [names[i][:30] for i in members[:6]]
        area_counts = Counter([areas[i] for i in members])
        lang_counts = Counter([langs[i] for i in members])
        dom_area = area_counts.most_common(1)[0]
        dom_lang = lang_counts.most_common(1)[0]
        mlat = np.mean([lats[i] for i in members])
        mlon = np.mean([lons[i] for i in members])
        print(f"  C{c}: {len(members)} traditions, centroid ({mlat:.0f}, {mlon:.0f})")
        print(f"    Area: {dom_area[0]} ({dom_area[1]}/{len(members)}) | Lang: {dom_lang[0]} ({dom_lang[1]}/{len(members)})")
        print(f"    Ex: {', '.join(member_names)}")

# === SAME-LANGUAGE vs DIFF-LANGUAGE MYTH DISTANCE ===
print("\n" + "="*100)
print("LANGUAGE FAMILY vs MYTH DISTANCE")
print("="*100)

same_mask = lang_cond == 0
diff_mask = lang_cond == 1
print(f"Same lang family: mean myth dist = {jaccard_cond[same_mask].mean():.4f} (n={same_mask.sum()})")
print(f"Diff lang family: mean myth dist = {jaccard_cond[diff_mask].mean():.4f} (n={diff_mask.sum()})")
u, p = mannwhitneyu(jaccard_cond[same_mask], jaccard_cond[diff_mask])
print(f"Mann-Whitney: U={u:.0f}, p={p:.2e}")

# === GEOGRAPHIC BINS ===
print("\n" + "="*100)
print("MYTH DISTANCE BY GEOGRAPHIC DISTANCE")
print("="*100)
bins = [0, 500, 1000, 2000, 3000, 5000, 8000, 12000, 20000]
print(f"{'Geo Dist (km)':>20} {'Mean Myth Dist':>15} {'N pairs':>10}")
for i in range(len(bins)-1):
    mask = (geo_cond >= bins[i]) & (geo_cond < bins[i+1])
    if mask.sum() > 0:
        print(f"{bins[i]:>8} - {bins[i+1]:>6} {jaccard_cond[mask].mean():>15.4f} {mask.sum():>10}")

# === SPECIFIC PAIR COMPARISONS ===
print("\n" + "="*100)
print("SPECIFIC TRADITION COMPARISONS")
print("="*100)

def find_idx(partial):
    for i in range(n):
        if partial.lower() in names[i].lower():
            return i
    return None

pairs = [
    ('Tlingit', 'Inupiat'),
    ('Tlingit', 'Chukchi'),
    ('Samoa', 'Tonga'),
    ('Samoa', 'Palestine'),
    ('Sumer', 'Akkad'),
    ('Sumer', 'Persia'),
    ('India', 'Persia'),
    ('Greek', 'Tlingit'),
    ('Hausa', 'Kashmiri'),
    ('Dogon', 'Greek'),
    ('Dogon', 'Akan'),
    ('Guarani', 'Tlingit'),
    ('Guarani', 'Greek'),
    ('Trans New Guinea', 'Samoa'),
    ('Torres Strait', 'Tlingit'),
]

for na, nb in pairs:
    ia = find_idx(na)
    ib = find_idx(nb)
    if ia is None or ib is None:
        print(f"  Not found: {na if ia is None else nb}")
        continue
    jd = jaccard_sq[ia, ib]
    gd = geo_sq[ia, ib]
    sl = "Same" if lang_sq[ia, ib] == 0 else "Diff"
    print(f"  {names[ia][:35]:35} <-> {names[ib][:35]:35}")
    print(f"    Jaccard: {jd:.3f} (sim {1-jd:.3f}) | Geo: {gd:.0f}km | Lang: {sl} ({langs[ia]} / {langs[ib]})")

# === THE KEY QUESTION: Which predicts better? ===
print("\n" + "="*100)
print("VARIANCE DECOMPOSITION: What explains myth distance?")
print("="*100)

from sklearn.linear_model import LinearRegression

# Subsample for speed (random 100k pairs)
np.random.seed(42)
n_pairs = len(jaccard_cond)
if n_pairs > 100000:
    sample_idx = np.random.choice(n_pairs, 100000, replace=False)
else:
    sample_idx = np.arange(n_pairs)

y = jaccard_cond[sample_idx]
X_geo = geo_cond[sample_idx].reshape(-1, 1)
X_lang = lang_cond[sample_idx].reshape(-1, 1)
X_both = np.column_stack([geo_cond[sample_idx], lang_cond[sample_idx]])

# R-squared for each predictor
lr_geo = LinearRegression().fit(X_geo, y)
lr_lang = LinearRegression().fit(X_lang, y)
lr_both = LinearRegression().fit(X_both, y)

r2_geo = lr_geo.score(X_geo, y)
r2_lang = lr_lang.score(X_lang, y)
r2_both = lr_both.score(X_both, y)

print(f"R² (geography only):  {r2_geo:.4f}")
print(f"R² (language only):   {r2_lang:.4f}")
print(f"R² (geography + language): {r2_both:.4f}")
print(f"R² unique to geography: {r2_both - r2_lang:.4f}")
print(f"R² unique to language:  {r2_both - r2_geo:.4f}")
print(f"R² shared:              {r2_geo + r2_lang - r2_both:.4f}")
print(f"R² unexplained:         {1 - r2_both:.4f}")

# === SAVE ===
np.save('eyeball-results/jaccard_distances.npy', jaccard_cond)
np.save('eyeball-results/geo_distances.npy', geo_cond)
np.save('eyeball-results/tradition_names.npy', np.array(names))

print("\nDone.")
