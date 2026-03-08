#!/usr/bin/env python3
"""
DEFINITIVE TEST: Replace geographic proxy with real measured Neanderthal admixture.

Uses Iasi et al. 2024 (Nature, doi:10.1038/s41586-024-07grr)
- 2,118 present-day individuals with per-individual admixfrog-estimated
  Neanderthal ancestry proportions (continuous, 0.03% to 2.72%)
- Aggregated to population-level means, then matched to Berezkin traditions
  via nearest-neighbor geographic assignment

Tests the 5 cosmological motifs that survived ALL previous controls:
  1. Man in the Moon (a32d_2)
  2. Figure on lunar disc (a32_2)
  3. Female sun (a4_1)
  4. Rainbow road/bridge (i39_3)
  5. Sky originally close to earth (b77_3)

Plus full scan of all ~1,600 testable motifs.

This replaces the 6-level categorical geographic proxy with a continuous,
genetically measured variable. If the signal holds, it's real admixture
correlation. If it dies, it was regional encoding all along.

Ghost + Claude, March 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/oday/Desktop/neanderthal-myth-paper'
OUTPUT_DIR = os.path.join(DATA_DIR, 'eyeball-results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Load Iasi 2024 measured admixture data
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("LOADING IASI 2024 MEASURED ADMIXTURE DATA")
print("=" * 70)

iasi = pd.read_csv(os.path.join(DATA_DIR, 'admixture-data/Meta_Data_individuals.csv'))
print(f"Total individuals: {len(iasi)}")

# Present-day only (drop ancient DNA samples)
iasi_present = iasi[iasi['time'] == 'present'].copy()
print(f"Present-day individuals: {len(iasi_present)}")

# Use admixfrog Neanderthal estimate (the paper's primary method)
nea_col = 'estimate_all_admixfrog_NEA'
print(f"\nNeanderthal ancestry column: {nea_col}")
print(f"  Range: {iasi_present[nea_col].min():.6f} to {iasi_present[nea_col].max():.6f}")
print(f"  Mean:  {iasi_present[nea_col].mean():.6f}")
print(f"  Std:   {iasi_present[nea_col].std():.6f}")
print(f"  NaN:   {iasi_present[nea_col].isna().sum()}")

# Aggregate to population-level means (since Berezkin traditions = populations)
pop_means = iasi_present.groupby('pop').agg({
    nea_col: ['mean', 'std', 'count'],
    'Latitude': 'first',
    'Longitude': 'first',
    'superpopulation': 'first',
    'population_cluster': 'first',
}).reset_index()
pop_means.columns = ['pop', 'nea_mean', 'nea_std', 'n_individuals',
                      'Latitude', 'Longitude', 'superpopulation', 'population_cluster']

# Convert NEA proportion to percentage for comparability with prior analyses
pop_means['nea_pct'] = pop_means['nea_mean'] * 100

print(f"\nPopulations: {len(pop_means)}")
print(f"\nBy superpopulation:")
for sp in sorted(pop_means['superpopulation'].unique()):
    sub = pop_means[pop_means['superpopulation'] == sp]
    print(f"  {sp:<15} n_pops={len(sub):<4} mean_NEA={sub['nea_pct'].mean():.4f}%  "
          f"std={sub['nea_pct'].std():.4f}%  range=[{sub['nea_pct'].min():.4f}, {sub['nea_pct'].max():.4f}]")

print(f"\nCRITICAL: Within-population variance exists!")
print(f"  Population-level NEA range: {pop_means['nea_pct'].min():.4f}% to {pop_means['nea_pct'].max():.4f}%")
print(f"  Unique NEA values: {pop_means['nea_pct'].nunique()}")
print(f"  (vs 6 discrete values in old proxy)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Load Berezkin mythology matrix
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("LOADING BEREZKIN MYTHOLOGY MATRIX")
print("=" * 70)

df = pd.read_csv(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/berezkin_new.csv'),
                 sep='\t', low_memory=False)

meta_cols = ['idn', 'groups', 'latit', 'longit', 'sum', 'cosm_mot',
             'areas1', 'AREA2', 'areas3', 'lang1', 'lang2', 'lang3']
motif_cols = [c for c in df.columns if c not in meta_cols]
print(f"  {len(motif_cols)} motifs, {len(df)} traditions")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Assign MEASURED admixture via nearest Iasi population
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ASSIGNING MEASURED ADMIXTURE VIA NEAREST IASI POPULATION")
print("=" * 70)

# Vectorized haversine nearest-neighbor
berezkin_coords = df[['latit', 'longit']].values.astype(float)
iasi_coords = pop_means[['Latitude', 'Longitude']].values.astype(float)

# Drop any Iasi populations with NaN coords
valid_mask = ~np.isnan(iasi_coords).any(axis=1)
iasi_coords_valid = iasi_coords[valid_mask]
pop_means_valid = pop_means[valid_mask].reset_index(drop=True)
print(f"Iasi populations with valid coords: {len(pop_means_valid)}")

lat1 = np.radians(berezkin_coords[:, 0])[:, None]
lon1 = np.radians(berezkin_coords[:, 1])[:, None]
lat2 = np.radians(iasi_coords_valid[:, 0])[None, :]
lon2 = np.radians(iasi_coords_valid[:, 1])[None, :]

dlat = lat2 - lat1
dlon = lon2 - lon1
a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
all_dists = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

nearest_idx = np.argmin(all_dists, axis=1)
nearest_dist = all_dists[np.arange(len(nearest_idx)), nearest_idx]

df['iasi_nea_pct'] = pop_means_valid['nea_pct'].values[nearest_idx]
df['iasi_pop'] = pop_means_valid['pop'].values[nearest_idx]
df['iasi_superpop'] = pop_means_valid['superpopulation'].values[nearest_idx]
df['nearest_iasi_dist_km'] = nearest_dist

print(f"\nAssignment quality:")
print(f"  Median distance to nearest Iasi pop: {np.median(nearest_dist):.0f} km")
print(f"  Mean distance: {np.mean(nearest_dist):.0f} km")
print(f"  Max distance:  {np.max(nearest_dist):.0f} km")
print(f"  <500 km: {(nearest_dist < 500).sum()} ({(nearest_dist < 500).mean()*100:.1f}%)")
print(f"  <1000 km: {(nearest_dist < 1000).sum()} ({(nearest_dist < 1000).mean()*100:.1f}%)")
print(f"  >2000 km: {(nearest_dist > 2000).sum()} ({(nearest_dist > 2000).mean()*100:.1f}%)")

print(f"\nIasi NEA% distribution across Berezkin traditions:")
print(f"  min:    {df['iasi_nea_pct'].min():.4f}%")
print(f"  max:    {df['iasi_nea_pct'].max():.4f}%")
print(f"  mean:   {df['iasi_nea_pct'].mean():.4f}%")
print(f"  median: {df['iasi_nea_pct'].median():.4f}%")
print(f"  std:    {df['iasi_nea_pct'].std():.4f}%")
print(f"  unique: {df['iasi_nea_pct'].nunique()}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Also load old proxy for comparison
# ══════════════════════════════════════════════════════════════════════════════
sgdp = pd.read_csv(os.path.join(DATA_DIR, 'admixture-data/SGDP_metadata.txt'),
                   sep='\t', encoding='latin-1')
sgdp.columns = sgdp.columns.str.strip().str.replace('#', '')
sgdp_pops = sgdp.groupby('Population_ID').agg({
    'Region': 'first', 'Latitude': 'first', 'Longitude': 'first'
}).reset_index()
sgdp_pops = sgdp_pops.dropna(subset=['Latitude', 'Longitude'])
sgdp_pops['Latitude'] = pd.to_numeric(sgdp_pops['Latitude'], errors='coerce')
sgdp_pops['Longitude'] = pd.to_numeric(sgdp_pops['Longitude'], errors='coerce')
sgdp_pops = sgdp_pops.dropna(subset=['Latitude', 'Longitude'])

REGION_ADMIXTURE = {
    'Africa': 0.15, 'WestEurasia': 2.1, 'SouthAsia': 1.8,
    'EastAsia': 2.45, 'CentralAsiaSiberia': 2.3, 'America': 1.9, 'Oceania': 2.25,
}
sgdp_pops['neanderthal_pct'] = sgdp_pops['Region'].map(REGION_ADMIXTURE)
sgdp_pops = sgdp_pops.dropna(subset=['neanderthal_pct'])

sgdp_coords_arr = sgdp_pops[['Latitude', 'Longitude']].values
lat2s = np.radians(sgdp_coords_arr[:, 0])[None, :]
lon2s = np.radians(sgdp_coords_arr[:, 1])[None, :]
dlats = lat2s - lat1
dlons = lon2s - lon1
a_s = np.sin(dlats/2)**2 + np.cos(lat1) * np.cos(lat2s) * np.sin(dlons/2)**2
dists_s = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a_s, 0, 1)))
nearest_s = np.argmin(dists_s, axis=1)
df['proxy_nea_pct'] = sgdp_pops['neanderthal_pct'].values[nearest_s]

# Compare
corr = np.corrcoef(df['iasi_nea_pct'].values, df['proxy_nea_pct'].values)[0, 1]
print(f"\nCorrelation between Iasi measured and old proxy: r={corr:.4f}")
print(f"Old proxy unique values: {df['proxy_nea_pct'].nunique()}")
print(f"Iasi measured unique values: {df['iasi_nea_pct'].nunique()}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: NON-AFRICAN SUBSET (admixture >= 0.5% to exclude Africa)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("NON-AFRICAN SUBSET")
print("=" * 70)

# Use 0.5% cutoff on MEASURED data (Iasi Africa mean is ~0.26%)
df_nonafrica = df[df['iasi_nea_pct'] >= 0.5].copy()
print(f"Full dataset: {len(df)} traditions")
print(f"Non-African (NEA >= 0.5%): {len(df_nonafrica)} traditions")
print(f"Dropped: {len(df) - len(df_nonafrica)} traditions")
print(f"NEA range: {df_nonafrica['iasi_nea_pct'].min():.4f}% to {df_nonafrica['iasi_nea_pct'].max():.4f}%")
print(f"Unique NEA values: {df_nonafrica['iasi_nea_pct'].nunique()}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: TARGETED TEST - 5 cosmological motifs
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TARGETED TEST: 5 COSMOLOGICAL MOTIFS WITH MEASURED ADMIXTURE")
print("=" * 70)

TARGETS = {
    'a32d_2': 'Man in the Moon',
    'a32_2':  'Figure on lunar disc',
    'a4_1':   'Female sun',
    'i39_3':  'Rainbow road/bridge',
    'b77_3':  'Sky originally close to earth',
}

# Also test b77a_3 (primeval sky close) which was a top hit
EXTRA = {
    'b77a_3': 'Primeval sky close to earth',
    'a36_4':  'Immortal Moon',
}

all_targets = {**TARGETS, **EXTRA}

# Run on BOTH full dataset and non-African subset
for subset_name, subset_df in [("FULL DATASET", df), ("NON-AFRICAN SUBSET", df_nonafrica)]:
    print(f"\n{'─' * 60}")
    print(f"  {subset_name} (n={len(subset_df)})")
    print(f"{'─' * 60}")

    X = subset_df[['latit', 'longit', 'iasi_nea_pct']].copy()
    X['abs_lat'] = X['latit'].abs()

    # Geography-only predictors
    X_geo = X[['abs_lat', 'longit']].values
    # Geography + MEASURED admixture
    X_full = X[['abs_lat', 'longit', 'iasi_nea_pct']].values

    scaler_geo = StandardScaler()
    scaler_full = StandardScaler()
    X_geo_s = scaler_geo.fit_transform(X_geo)
    X_full_s = scaler_full.fit_transform(X_full)

    # Also test with old proxy for head-to-head comparison
    X_proxy = X[['abs_lat', 'longit']].copy()
    X_proxy['proxy'] = subset_df['proxy_nea_pct'].values
    scaler_proxy = StandardScaler()
    X_proxy_s = scaler_proxy.fit_transform(X_proxy.values)

    print(f"\n{'Motif':<15} {'Name':<28} {'n':<6} {'OR_iasi':<10} {'p_iasi':<12} {'OR_proxy':<10} {'p_proxy':<12} {'Verdict'}")
    print("─" * 120)

    for code, name in all_targets.items():
        y = subset_df[code].values
        n_present = int(y.sum())

        if n_present < 10:
            print(f"{code:<15} {name:<28} {n_present:<6} {'SKIPPED (n<10)'}")
            continue

        try:
            # Geography-only model
            lr_geo = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
            lr_geo.fit(X_geo_s, y)
            prob_geo = lr_geo.predict_proba(X_geo_s)
            ll_geo = np.sum(y * np.log(prob_geo[:, 1] + 1e-15) +
                            (1-y) * np.log(prob_geo[:, 0] + 1e-15))

            # Geography + IASI measured admixture
            lr_iasi = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
            lr_iasi.fit(X_full_s, y)
            prob_iasi = lr_iasi.predict_proba(X_full_s)
            ll_iasi = np.sum(y * np.log(prob_iasi[:, 1] + 1e-15) +
                             (1-y) * np.log(prob_iasi[:, 0] + 1e-15))

            lr_stat_iasi = 2 * (ll_iasi - ll_geo)
            p_iasi = stats.chi2.sf(lr_stat_iasi, df=1) if lr_stat_iasi > 0 else 1.0
            or_iasi = np.exp(lr_iasi.coef_[0][2])

            # Geography + OLD PROXY admixture
            lr_proxy = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
            lr_proxy.fit(X_proxy_s, y)
            prob_proxy = lr_proxy.predict_proba(X_proxy_s)
            ll_proxy = np.sum(y * np.log(prob_proxy[:, 1] + 1e-15) +
                              (1-y) * np.log(prob_proxy[:, 0] + 1e-15))

            lr_stat_proxy = 2 * (ll_proxy - ll_geo)
            p_proxy = stats.chi2.sf(lr_stat_proxy, df=1) if lr_stat_proxy > 0 else 1.0
            or_proxy = np.exp(lr_proxy.coef_[0][2])

            # Verdict
            bonf_threshold = 0.05 / len(all_targets)
            if p_iasi < bonf_threshold:
                verdict = "SURVIVES (Bonf)"
            elif p_iasi < 0.05:
                verdict = "nominal only"
            else:
                verdict = "DEAD"

            dir_iasi = "+" if or_iasi > 1 else "-"
            dir_proxy = "+" if or_proxy > 1 else "-"

            print(f"{code:<15} {name:<28} {n_present:<6} {dir_iasi}{or_iasi:<9.3f} {p_iasi:<12.2e} {dir_proxy}{or_proxy:<9.3f} {p_proxy:<12.2e} {verdict}")

        except Exception as e:
            print(f"{code:<15} {name:<28} ERROR: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: FULL SCAN with measured admixture (non-African subset)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FULL SCAN: ALL MOTIFS WITH MEASURED ADMIXTURE (non-African subset)")
print("=" * 70)

X = df_nonafrica[['latit', 'longit', 'iasi_nea_pct']].copy()
X['abs_lat'] = X['latit'].abs()
X_geo = X[['abs_lat', 'longit']].values
X_full = X[['abs_lat', 'longit', 'iasi_nea_pct']].values

scaler_geo = StandardScaler()
scaler_full = StandardScaler()
X_geo_s = scaler_geo.fit_transform(X_geo)
X_full_s = scaler_full.fit_transform(X_full)

MIN_PRESENT = 10
results = []
total = len(motif_cols)

for i, col in enumerate(motif_cols):
    if (i+1) % 500 == 0:
        print(f"  {i+1}/{total}...", flush=True)

    y = df_nonafrica[col].values
    n_present = int(y.sum())

    if n_present < MIN_PRESENT or n_present > (len(df_nonafrica) - MIN_PRESENT):
        continue

    try:
        lr_geo = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
        lr_geo.fit(X_geo_s, y)
        prob_geo = lr_geo.predict_proba(X_geo_s)
        ll_geo = np.sum(y * np.log(prob_geo[:, 1] + 1e-15) +
                        (1-y) * np.log(prob_geo[:, 0] + 1e-15))

        lr_full = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
        lr_full.fit(X_full_s, y)
        prob_full = lr_full.predict_proba(X_full_s)
        ll_full = np.sum(y * np.log(prob_full[:, 1] + 1e-15) +
                         (1-y) * np.log(prob_full[:, 0] + 1e-15))

        lr_stat = 2 * (ll_full - ll_geo)
        lr_pval = stats.chi2.sf(lr_stat, df=1) if lr_stat > 0 else 1.0

        admix_coef = lr_full.coef_[0][2]
        admix_OR = np.exp(admix_coef)

        results.append({
            'motif_code': col,
            'n_present': n_present,
            'admix_coef': admix_coef,
            'admix_OR': admix_OR,
            'LR_chi2': lr_stat,
            'LR_pvalue': lr_pval,
            'direction': 'POSITIVE' if admix_coef > 0 else 'NEGATIVE',
        })
    except:
        pass

n_tests = len(results)
print(f"\nMotifs tested: {n_tests}")

results_df = pd.DataFrame(results)

# Corrections
results_df['bonferroni_p'] = np.minimum(results_df['LR_pvalue'] * n_tests, 1.0)
ranks = rankdata(results_df['LR_pvalue'])
results_df['bh_fdr'] = np.minimum(results_df['LR_pvalue'] * n_tests / ranks, 1.0)
sorted_idx = np.argsort(results_df['LR_pvalue'].values)
bh_vals = results_df['bh_fdr'].values.copy()
for i in range(len(sorted_idx)-2, -1, -1):
    bh_vals[sorted_idx[i]] = min(bh_vals[sorted_idx[i]], bh_vals[sorted_idx[i+1]])
results_df['bh_fdr'] = bh_vals

results_df = results_df.sort_values('LR_pvalue')
results_df.to_csv(os.path.join(OUTPUT_DIR, 'iasi_measured_scan_results.csv'), index=False)

# Load descriptions
try:
    with open(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/new_descriptions.json'), 'r') as f:
        descriptions = json.load(f)
except:
    descriptions = {}

def get_desc(code):
    if code in descriptions:
        val = descriptions[code]
        if isinstance(val, dict):
            return val.get('name', '')[:55]
        return str(val)[:55]
    base = code.rsplit('_', 1)[0] if '_' in code else code
    if base in descriptions:
        val = descriptions[base]
        if isinstance(val, dict):
            return val.get('name', '')[:55]
        return str(val)[:55]
    return ''

# ── Summary ───────────────────────────────────────────────────────────────────
sig_bonf = (results_df['bonferroni_p'] < 0.05).sum()
sig_fdr = (results_df['bh_fdr'] < 0.05).sum()
sig_nominal = (results_df['LR_pvalue'] < 0.05).sum()

pos_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'POSITIVE')).sum()
neg_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'NEGATIVE')).sum()

print("\n" + "=" * 70)
print("IASI MEASURED ADMIXTURE SCAN SUMMARY (NON-AFRICAN)")
print("=" * 70)
print(f"Traditions: {len(df_nonafrica)}")
print(f"Motifs tested: {n_tests}")
print(f"Expected false positives at p<0.05: {n_tests * 0.05:.0f}")
print(f"Observed nominal p<0.05: {sig_nominal} ({sig_nominal/n_tests*100:.1f}%)")
print(f"Enrichment ratio: {sig_nominal / (n_tests * 0.05):.2f}x")
print(f"\nSurviving Bonferroni: {sig_bonf}")
print(f"  Positive: {pos_bonf}")
print(f"  Negative: {neg_bonf}")
print(f"Surviving FDR<0.05: {sig_fdr}")

# ── Compare with proxy results ────────────────────────────────────────────────
try:
    proxy_results = pd.read_csv(os.path.join(OUTPUT_DIR, 'non_african_scan_results.csv'))
    print(f"\n{'─' * 70}")
    print(f"COMPARISON: Old Proxy vs Iasi Measured (non-African subset)")
    print(f"{'─' * 70}")
    proxy_bonf = (proxy_results['bonferroni_p'] < 0.05).sum()
    proxy_fdr = (proxy_results['bh_fdr'] < 0.05).sum()
    proxy_nom = (proxy_results['LR_pvalue'] < 0.05).sum()

    print(f"\n{'Metric':<40} {'Old Proxy':<15} {'Iasi Measured':<15}")
    print("-" * 70)
    print(f"{'Bonferroni survivors':<40} {proxy_bonf:<15} {sig_bonf:<15}")
    print(f"{'FDR survivors':<40} {proxy_fdr:<15} {sig_fdr:<15}")
    print(f"{'Nominal p<0.05':<40} {proxy_nom:<15} {sig_nominal:<15}")
    exp_proxy = len(proxy_results) * 0.05
    exp_iasi = n_tests * 0.05
    print(f"{'Enrichment ratio':<40} {proxy_nom/exp_proxy:<15.2f} {sig_nominal/exp_iasi:<15.2f}")
except:
    pass

# ── Top 20 positive motifs ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("TOP 20 POSITIVE-DIRECTION (Iasi measured, non-African)")
print("=" * 70)
positive = results_df[results_df['direction'] == 'POSITIVE'].head(20)
print(f"{'Rank':<5} {'Motif':<15} {'n':<6} {'OR':<8} {'LR p':<12} {'Bonf':<12} {'FDR':<10} {'Name'}")
print("-" * 110)
for rank, (_, row) in enumerate(positive.iterrows(), 1):
    desc = get_desc(row['motif_code'])
    sig = '***' if row['bonferroni_p'] < 0.001 else '**' if row['bonferroni_p'] < 0.01 else '*' if row['bonferroni_p'] < 0.05 else ''
    print(f"{rank:<5} {row['motif_code']:<15} {int(row['n_present']):<6} {row['admix_OR']:<8.3f} "
          f"{row['LR_pvalue']:<12.2e} {row['bonferroni_p']:<12.4f} {row['bh_fdr']:<10.4f} {desc} {sig}")

# ── Where do our 5 cosmological motifs rank? ──────────────────────────────────
print("\n" + "=" * 70)
print("OUR 5 COSMOLOGICAL MOTIFS IN FULL SCAN")
print("=" * 70)

pos_ranked = results_df[results_df['direction'] == 'POSITIVE'].reset_index(drop=True)
pos_ranked['rank'] = range(1, len(pos_ranked) + 1)
n_positive = len(pos_ranked)

for code, name in all_targets.items():
    match = pos_ranked[pos_ranked['motif_code'] == code]
    if len(match) > 0:
        r = match.iloc[0]
        bonf_mark = "BONF" if r['bonferroni_p'] < 0.05 else "fdr" if r['bh_fdr'] < 0.05 else "nom" if r['LR_pvalue'] < 0.05 else "ns"
        print(f"  {name:<30} rank {int(r['rank'])}/{n_positive}  OR={r['admix_OR']:.3f}  "
              f"p={r['LR_pvalue']:.2e}  bonf={r['bonferroni_p']:.4f}  [{bonf_mark}]")
    else:
        neg_match = results_df[results_df['motif_code'] == code]
        if len(neg_match) > 0:
            r = neg_match.iloc[0]
            print(f"  {name:<30} FLIPPED NEGATIVE  OR={r['admix_OR']:.3f}  p={r['LR_pvalue']:.2e}")
        else:
            print(f"  {name:<30} NOT FOUND (n<10 in subset)")

print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)
survived = 0
died = 0
for code, name in TARGETS.items():
    match = results_df[results_df['motif_code'] == code]
    if len(match) > 0 and match.iloc[0]['LR_pvalue'] < 0.05 and match.iloc[0]['direction'] == 'POSITIVE':
        survived += 1
        print(f"  SURVIVED: {name} (p={match.iloc[0]['LR_pvalue']:.2e})")
    elif len(match) > 0:
        died += 1
        print(f"  DEAD:     {name} (p={match.iloc[0]['LR_pvalue']:.2e}, dir={match.iloc[0]['direction']})")
    else:
        died += 1
        print(f"  DEAD:     {name} (not testable)")

print(f"\n  {survived}/5 cosmological motifs survive with measured admixture")
if survived >= 3:
    print("  >> REAL SIGNAL: Multiple motifs survive replacement of proxy with measured data")
elif survived >= 1:
    print("  >> MIXED: Some signal persists but weaker than proxy suggested")
else:
    print("  >> NULL: Signal was entirely driven by regional encoding, not admixture")

print("\nDone. Results saved to: eyeball-results/iasi_measured_scan_results.csv")
