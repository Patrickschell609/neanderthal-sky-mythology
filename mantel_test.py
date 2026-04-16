#!/usr/bin/env python3
"""
Neanderthal Cultural Admixture: Mantel Test + Improved Analysis
================================================================
1. Better admixture assignment via nearest SGDP population
2. Partial Mantel test: myth distance ~ admixture distance | geographic distance
3. Per-motif logistic regression with latitude + admixture as predictors
4. Permutation-based significance

Ghost + Claude, March 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform, cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/oday/Desktop/neanderthal-myth-paper'
OUTPUT_DIR = os.path.join(DATA_DIR, 'eyeball-results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load all data ──────────────────────────────────────────────────────────────
print("Loading data...")
motifs = pd.read_csv(os.path.join(DATA_DIR, 'berezkin-data/key-motifs-subset.csv'))
admix_table = pd.read_csv(os.path.join(DATA_DIR, 'admixture-data/population_admixture_table.csv'))

# Load SGDP metadata for better geographic matching
sgdp = pd.read_csv(os.path.join(DATA_DIR, 'admixture-data/SGDP_metadata.txt'), sep='\t', encoding='latin-1')
sgdp.columns = sgdp.columns.str.strip().str.replace('#', '')

# Get unique SGDP populations with coordinates and regions
sgdp_pops = sgdp.groupby('Population_ID').agg({
    'Region': 'first',
    'Latitude': 'first',
    'Longitude': 'first'
}).reset_index()
sgdp_pops = sgdp_pops.dropna(subset=['Latitude', 'Longitude'])
sgdp_pops['Latitude'] = pd.to_numeric(sgdp_pops['Latitude'], errors='coerce')
sgdp_pops['Longitude'] = pd.to_numeric(sgdp_pops['Longitude'], errors='coerce')
sgdp_pops = sgdp_pops.dropna(subset=['Latitude', 'Longitude'])

print(f"  Berezkin traditions: {len(motifs)}")
print(f"  SGDP populations: {len(sgdp_pops)}")

# ── Assign admixture via SGDP region + nearest-neighbor ───────────────────────
# Map SGDP regions to admixture estimates (midpoint of published ranges)
REGION_ADMIXTURE = {
    'Africa': 0.15,           # 0.0-0.3%
    'WestEurasia': 2.1,       # 1.8-2.4%
    'SouthAsia': 1.8,         # 1.5-2.1%
    'EastAsia': 2.45,         # 2.3-2.6%
    'CentralAsiaSiberia': 2.3,# 2.0-2.6%
    'America': 1.9,           # 1.4-2.4%
    'Oceania': 2.25,          # mixed: 2.0-2.5% Neanderthal
}

sgdp_pops['neanderthal_pct'] = sgdp_pops['Region'].map(REGION_ADMIXTURE)
sgdp_pops = sgdp_pops.dropna(subset=['neanderthal_pct'])

def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine distance in km."""
    R = 6371
    lat1, lat2, lon1, lon2 = map(np.radians, [lat1, lat2, lon1, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

print("\nAssigning admixture via nearest SGDP population (vectorized)...")
# Vectorized: compute all pairwise distances at once
berezkin_coords = motifs[['lat', 'lon']].values  # (926, 2)
sgdp_coords = sgdp_pops[['Latitude', 'Longitude']].values  # (142, 2)

# Haversine vectorized over all pairs
lat1 = np.radians(berezkin_coords[:, 0])[:, None]  # (926, 1)
lon1 = np.radians(berezkin_coords[:, 1])[:, None]
lat2 = np.radians(sgdp_coords[:, 0])[None, :]      # (1, 142)
lon2 = np.radians(sgdp_coords[:, 1])[None, :]

dlat = lat2 - lat1
dlon = lon2 - lon1
a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
all_dists = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))  # (926, 142)

nearest_idx = np.argmin(all_dists, axis=1)
motifs['neanderthal_pct_nn'] = sgdp_pops['neanderthal_pct'].values[nearest_idx]
motifs['nearest_sgdp'] = sgdp_pops['Population_ID'].values[nearest_idx]
motifs['dist_to_sgdp_km'] = all_dists[np.arange(len(motifs)), nearest_idx]

print(f"  Mean distance to nearest SGDP population: {motifs['dist_to_sgdp_km'].mean():.0f} km")
print(f"  Median distance: {motifs['dist_to_sgdp_km'].median():.0f} km")
print(f"  Max distance: {motifs['dist_to_sgdp_km'].max():.0f} km")

# Also keep the old crude assignment for comparison
def assign_admixture_crude(lat, lon):
    if lat < 15 and -20 < lon < 55 and lat > -40: return 0.15
    if 15 <= lat < 37 and -20 < lon < 45: return 1.5
    if 15 <= lat < 40 and 30 < lon < 65: return 1.85
    if 35 <= lat < 72 and -25 < lon < 45: return 2.1
    if 5 <= lat < 38 and 65 <= lon < 98: return 1.8
    if lat >= 40 and 45 <= lon < 120: return 2.3
    if lat < 55 and 98 <= lon < 150: return 2.45
    if -10 < lat < 25 and 95 < lon < 150: return 2.0
    if 30 < lat < 46 and 128 < lon < 146: return 2.45
    if -45 < lat < -10 and 110 < lon < 155: return 2.3
    if -12 < lat < 0 and 140 < lon < 175: return 2.25
    if -25 < lat < 25 and lon > 155: return 1.5
    if lat > 25 and -170 < lon < -50: return 1.9
    if 7 < lat <= 25 and -120 < lon < -60: return 1.5
    if lat <= 7 and -85 < lon < -30: return 1.9
    if lat >= 60 and lon < -50: return 2.0
    return 1.5

motifs['neanderthal_pct_crude'] = motifs.apply(lambda r: assign_admixture_crude(r['lat'], r['lon']), axis=1)

# ── Define motifs ──────────────────────────────────────────────────────────────
KEY_MOTIFS = {
    'Snake-to-dragon': 'Snake turns into dragon (i76a_8)',
    'Cosmic hunt': 'Cosmic hunt (b42_2)',
    'Earth-diver': 'Earth-diver (c6d_3)',
    'Thunder vs serpent': 'Thunder against serpent (k41_10)',
    'Horned serpent': 'Horned serpent (i13a_8)',
    'Rainbow serpent': 'Rainbow serpent (i41_3)',
    'Cloud serpent': 'Cloud serpent (i7_3)',
}

# ── Haversine distance matrix for all traditions ──────────────────────────────
print("\nBuilding geographic distance matrix (926x926)...")
coords = motifs[['lat', 'lon']].values
n = len(coords)

# Vectorized haversine using pdist
def haversine_pdist(coords):
    """Compute pairwise haversine distances for coordinate array."""
    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])
    n = len(lat)

    # Build pairwise differences using broadcasting
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat/2)**2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon/2)**2
    dist_matrix = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return dist_matrix

geo_dist = haversine_pdist(coords)
print(f"  Shape: {geo_dist.shape}")

# ── Admixture distance matrix ─────────────────────────────────────────────────
print("Building admixture distance matrix...")
admix_vals = motifs['neanderthal_pct_nn'].values
admix_dist = np.abs(admix_vals[:, None] - admix_vals[None, :])

# ── Per-motif Mantel + Partial Mantel ──────────────────────────────────────────
def mantel_test(X, Y, n_perms=999):
    """Mantel test: correlation between two distance matrices.
    Returns Pearson r and permutation p-value."""
    # Extract upper triangle (excluding diagonal)
    n = X.shape[0]
    iu = np.triu_indices(n, k=1)
    x = X[iu]
    y = Y[iu]

    observed_r = np.corrcoef(x, y)[0, 1]

    # Permutation test
    count = 0
    indices = np.arange(n)
    for _ in range(n_perms):
        perm = np.random.permutation(indices)
        Y_perm = Y[perm][:, perm]
        y_perm = Y_perm[iu]
        perm_r = np.corrcoef(x, y_perm)[0, 1]
        if perm_r >= observed_r:
            count += 1
    p_value = (count + 1) / (n_perms + 1)
    return observed_r, p_value

def partial_mantel(X, Y, Z, n_perms=999):
    """Partial Mantel test: correlation of X and Y controlling for Z.
    Uses residuals method."""
    n = X.shape[0]
    iu = np.triu_indices(n, k=1)
    x = X[iu]
    y = Y[iu]
    z = Z[iu]

    # Residualize X on Z
    from numpy.polynomial.polynomial import polyfit
    # Simple linear regression residuals
    z_mean = z.mean()
    z_var = np.sum((z - z_mean)**2)

    beta_xz = np.sum((x - x.mean()) * (z - z_mean)) / z_var
    x_resid = x - (x.mean() + beta_xz * (z - z_mean))

    beta_yz = np.sum((y - y.mean()) * (z - z_mean)) / z_var
    y_resid = y - (y.mean() + beta_yz * (z - z_mean))

    observed_r = np.corrcoef(x_resid, y_resid)[0, 1]

    # Permutation test on residuals
    count = 0
    indices = np.arange(n)
    for _ in range(n_perms):
        perm = np.random.permutation(indices)
        Y_perm = Y[perm][:, perm]
        y_perm = Y_perm[iu]
        y_resid_perm = y_perm - (y_perm.mean() + np.sum((y_perm - y_perm.mean()) * (z - z_mean)) / z_var * (z - z_mean))
        perm_r = np.corrcoef(x_resid, y_resid_perm)[0, 1]
        if perm_r >= observed_r:
            count += 1
    p_value = (count + 1) / (n_perms + 1)
    return observed_r, p_value

print("\n" + "="*70)
print("MANTEL TESTS: Per-Motif")
print("="*70)
print("(Using nearest-neighbor SGDP admixture assignment)")
print(f"Permutations: 999\n")

mantel_results = []

for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        continue

    n_present = motifs[col].sum()
    if n_present < 3:
        print(f"{label}: n={n_present}, skipping")
        continue

    # Build motif distance matrix (binary: 0 if same, 1 if different)
    vals = motifs[col].values
    motif_dist = np.abs(vals[:, None] - vals[None, :]).astype(float)

    print(f"{label} (n={n_present})...")

    # Simple Mantel: motif distance ~ admixture distance
    r_simple, p_simple = mantel_test(motif_dist, admix_dist, n_perms=999)

    # Partial Mantel: motif distance ~ admixture distance | geographic distance
    r_partial, p_partial = partial_mantel(motif_dist, admix_dist, geo_dist, n_perms=999)

    mantel_results.append({
        'motif': label, 'n_present': n_present,
        'mantel_r': r_simple, 'mantel_p': p_simple,
        'partial_mantel_r': r_partial, 'partial_mantel_p': p_partial,
    })

    sig_simple = '***' if p_simple < 0.001 else '**' if p_simple < 0.01 else '*' if p_simple < 0.05 else 'ns'
    sig_partial = '***' if p_partial < 0.001 else '**' if p_partial < 0.01 else '*' if p_partial < 0.05 else 'ns'

    print(f"  Mantel r = {r_simple:.4f}, p = {p_simple:.4f} {sig_simple}")
    print(f"  Partial Mantel (|geography) r = {r_partial:.4f}, p = {p_partial:.4f} {sig_partial}")
    print()

# ── Logistic Regression: Admixture + Latitude as Predictors ────────────────────
print("="*70)
print("LOGISTIC REGRESSION: Motif ~ Admixture + |Latitude| + Longitude")
print("="*70)
print("(Controls for spatial position while testing admixture effect)\n")

logreg_results = []

for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        continue

    n_present = motifs[col].sum()
    if n_present < 5:
        print(f"{label}: n={n_present}, skipping")
        continue

    y = motifs[col].values

    # Model 1: Geography only (latitude + longitude)
    X_geo = motifs[['lat', 'lon']].copy()
    X_geo['abs_lat'] = X_geo['lat'].abs()
    X_geo = X_geo[['abs_lat', 'lon']].values
    scaler_geo = StandardScaler()
    X_geo_s = scaler_geo.fit_transform(X_geo)

    lr_geo = LogisticRegression(max_iter=1000, penalty=None)
    lr_geo.fit(X_geo_s, y)
    ll_geo = np.sum(y * np.log(lr_geo.predict_proba(X_geo_s)[:, 1] + 1e-10) +
                    (1-y) * np.log(lr_geo.predict_proba(X_geo_s)[:, 0] + 1e-10))

    # Model 2: Geography + Admixture
    X_full = motifs[['lat', 'lon', 'neanderthal_pct_nn']].copy()
    X_full['abs_lat'] = X_full['lat'].abs()
    X_full = X_full[['abs_lat', 'lon', 'neanderthal_pct_nn']].values
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X_full)

    lr_full = LogisticRegression(max_iter=1000, penalty=None)
    lr_full.fit(X_full_s, y)
    ll_full = np.sum(y * np.log(lr_full.predict_proba(X_full_s)[:, 1] + 1e-10) +
                     (1-y) * np.log(lr_full.predict_proba(X_full_s)[:, 0] + 1e-10))

    # Likelihood ratio test (chi-squared, df=1)
    lr_stat = 2 * (ll_full - ll_geo)
    lr_pval = stats.chi2.sf(lr_stat, df=1) if lr_stat > 0 else 1.0

    # Get admixture coefficient
    admix_coef = lr_full.coef_[0][2]  # coefficient for admixture (scaled)
    admix_odds_ratio = np.exp(admix_coef)

    logreg_results.append({
        'motif': label, 'n_present': n_present,
        'admix_coef': admix_coef,
        'admix_OR': admix_odds_ratio,
        'LR_chi2': lr_stat,
        'LR_pvalue': lr_pval,
    })

    sig = '***' if lr_pval < 0.001 else '**' if lr_pval < 0.01 else '*' if lr_pval < 0.05 else 'ns'
    direction = 'POSITIVE' if admix_coef > 0 else 'NEGATIVE'

    print(f"{label} (n={n_present})")
    print(f"  Admixture coef (scaled): {admix_coef:.4f} ({direction})")
    print(f"  Odds ratio: {admix_odds_ratio:.3f}")
    print(f"  LR test (admixture adds to geography): chi2={lr_stat:.3f}, p={lr_pval:.4f} {sig}")
    print()

# ── Full Motif Matrix Mantel Test ──────────────────────────────────────────────
print("="*70)
print("FULL MATRIX MANTEL: All 23 key motifs combined")
print("="*70)

# Build combined motif distance matrix (Jaccard distance on all key motif columns)
motif_cols = [col for col in KEY_MOTIFS.values() if col in motifs.columns]
motif_matrix = motifs[motif_cols].values

# Jaccard distance
from scipy.spatial.distance import jaccard
motif_dist_full = squareform(pdist(motif_matrix, metric='jaccard'))
# Replace NaN (from identical zero vectors) with 0
motif_dist_full = np.nan_to_num(motif_dist_full, nan=0.0)

print(f"Motif columns used: {len(motif_cols)}")
print(f"Computing full Mantel test (this takes a minute)...")

r_full, p_full = mantel_test(motif_dist_full, admix_dist, n_perms=999)
print(f"  Full Mantel: r = {r_full:.4f}, p = {p_full:.4f}")

r_full_partial, p_full_partial = partial_mantel(motif_dist_full, admix_dist, geo_dist, n_perms=999)
print(f"  Partial Mantel (|geography): r = {r_full_partial:.4f}, p = {p_full_partial:.4f}")

# ── Comparison: Crude vs NN admixture assignment ───────────────────────────────
print("\n" + "="*70)
print("ASSIGNMENT METHOD COMPARISON")
print("="*70)
print(f"{'Motif':<25} {'Crude r':>10} {'NN r':>10} {'Crude p':>10} {'NN p':>10}")
print("-" * 70)

for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        continue
    n_present = motifs[col].sum()
    if n_present < 3:
        continue

    r_crude, p_crude = stats.pointbiserialr(motifs[col], motifs['neanderthal_pct_crude'])
    r_nn, p_nn = stats.pointbiserialr(motifs[col], motifs['neanderthal_pct_nn'])
    print(f"{label:<25} {r_crude:>10.4f} {r_nn:>10.4f} {p_crude:>10.4f} {p_nn:>10.4f}")

# ── Save all results ───────────────────────────────────────────────────────────
pd.DataFrame(mantel_results).to_csv(os.path.join(OUTPUT_DIR, 'mantel_results.csv'), index=False)
pd.DataFrame(logreg_results).to_csv(os.path.join(OUTPUT_DIR, 'logreg_results.csv'), index=False)

# ── Summary Figure ─────────────────────────────────────────────────────────────
print("\nGenerating summary figure...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Left: Mantel test results
if mantel_results:
    mr = pd.DataFrame(mantel_results).sort_values('partial_mantel_r', ascending=True)
    colors = ['#e74c3c' if p < 0.05 else '#95a5a6' for p in mr['partial_mantel_p']]

    y_pos = np.arange(len(mr))
    ax1.barh(y_pos, mr['partial_mantel_r'], color=colors, height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(mr['motif'])
    ax1.set_xlabel('Partial Mantel r (controlling for geography)')
    ax1.set_title('Mantel Test: Motif ~ Admixture | Geography', fontweight='bold')
    ax1.axvline(x=0, color='black', linewidth=0.5)

    for i, (_, row) in enumerate(mr.iterrows()):
        p = row['partial_mantel_p']
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax1.text(max(row['partial_mantel_r'] + 0.001, 0.001), i,
                f' p={p:.3f} {sig}', va='center', fontsize=9)

# Right: Logistic regression odds ratios
if logreg_results:
    lr = pd.DataFrame(logreg_results).sort_values('admix_OR', ascending=True)
    colors2 = ['#e74c3c' if p < 0.05 else '#95a5a6' for p in lr['LR_pvalue']]

    y_pos = np.arange(len(lr))
    ax2.barh(y_pos, lr['admix_OR'] - 1, left=1, color=colors2, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lr['motif'])
    ax2.set_xlabel('Odds Ratio (admixture effect, controlling for geography)')
    ax2.set_title('Logistic Regression: Admixture Adds to Geography?', fontweight='bold')
    ax2.axvline(x=1, color='black', linewidth=0.5, linestyle='--')

    for i, (_, row) in enumerate(lr.iterrows()):
        p = row['LR_pvalue']
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax2.text(max(row['admix_OR'] + 0.01, 1.01), i,
                f' OR={row["admix_OR"]:.2f}, p={p:.3f} {sig}', va='center', fontsize=9)

plt.suptitle('Neanderthal Admixture as Predictor of Myth Motif Presence\n(After Controlling for Geographic Distance)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'mantel_logreg_summary.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {OUTPUT_DIR}/mantel_logreg_summary.png")

# ── Final Summary ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print("\nMotifs that survive geographic controls:")
for res in mantel_results:
    if res['partial_mantel_p'] < 0.05:
        print(f"  * {res['motif']}: partial Mantel r={res['partial_mantel_r']:.4f}, p={res['partial_mantel_p']:.4f}")

print("\nMotifs where admixture adds predictive power beyond geography:")
for res in logreg_results:
    if res['LR_pvalue'] < 0.05:
        print(f"  * {res['motif']}: OR={res['admix_OR']:.2f}, LR p={res['LR_pvalue']:.4f}")

print("\nDone.")
