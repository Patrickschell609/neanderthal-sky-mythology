#!/usr/bin/env python3
"""
Non-African subset test: Does admixture signal survive when you remove
the Africa/non-Africa contrast?

Drop all traditions with admixture < 1.0%. Run same logistic regression
on Eurasian + Amerindian + Oceanian traditions only, where admixture
varies 1.4-2.6% instead of 0-2.6%.

Ghost + Claude, March 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json
import os
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/oday/Desktop/neanderthal-myth-paper'
OUTPUT_DIR = os.path.join(DATA_DIR, 'eyeball-results')

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading full Berezkin matrix...")
df = pd.read_csv(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/berezkin_new.csv'),
                 sep='\t', low_memory=False)

meta_cols = ['idn', 'groups', 'latit', 'longit', 'sum', 'cosm_mot', 'areas1', 'AREA2', 'areas3', 'lang1', 'lang2', 'lang3']
motif_cols = [c for c in df.columns if c not in meta_cols]

# SGDP nearest-neighbor admixture assignment (same as before)
sgdp = pd.read_csv(os.path.join(DATA_DIR, 'admixture-data/SGDP_metadata.txt'), sep='\t', encoding='latin-1')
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

berezkin_coords = df[['latit', 'longit']].values.astype(float)
sgdp_coords = sgdp_pops[['Latitude', 'Longitude']].values

lat1 = np.radians(berezkin_coords[:, 0])[:, None]
lon1 = np.radians(berezkin_coords[:, 1])[:, None]
lat2 = np.radians(sgdp_coords[:, 0])[None, :]
lon2 = np.radians(sgdp_coords[:, 1])[None, :]
dlat = lat2 - lat1
dlon = lon2 - lon1
a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
all_dists = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
nearest_idx = np.argmin(all_dists, axis=1)
df['neanderthal_pct'] = sgdp_pops['neanderthal_pct'].values[nearest_idx]
df['nearest_region'] = sgdp_pops['Region'].values[nearest_idx]

# ── SUBSET: Non-African only ──────────────────────────────────────────────────
print(f"\nFull dataset: {len(df)} traditions")
print(f"Admixture distribution:")
print(df['neanderthal_pct'].value_counts().sort_index())
print(f"\nRegion distribution:")
print(df['nearest_region'].value_counts())

df_nonafrica = df[df['neanderthal_pct'] >= 1.0].copy()
print(f"\n{'='*70}")
print(f"NON-AFRICAN SUBSET: {len(df_nonafrica)} traditions (dropped {len(df) - len(df_nonafrica)})")
print(f"{'='*70}")
print(f"Admixture range: {df_nonafrica['neanderthal_pct'].min():.2f}% - {df_nonafrica['neanderthal_pct'].max():.2f}%")
print(f"Admixture distribution:")
print(df_nonafrica['neanderthal_pct'].value_counts().sort_index())

# ── Prepare predictors ─────────────────────────────────────────────────────────
X = df_nonafrica[['latit', 'longit', 'neanderthal_pct']].copy()
X['abs_lat'] = X['latit'].abs()
X_geo = X[['abs_lat', 'longit']].values
X_full = X[['abs_lat', 'longit', 'neanderthal_pct']].values

scaler_geo = StandardScaler()
scaler_full = StandardScaler()
X_geo_s = scaler_geo.fit_transform(X_geo)
X_full_s = scaler_full.fit_transform(X_full)

# ── Scan all motifs ────────────────────────────────────────────────────────────
print(f"\nScanning {len(motif_cols)} motifs on non-African subset...")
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

print(f"\nMotifs tested: {len(results)}")

results_df = pd.DataFrame(results)
n_tests = len(results_df)

# Corrections
results_df['bonferroni_p'] = np.minimum(results_df['LR_pvalue'] * n_tests, 1.0)
from scipy.stats import rankdata
ranks = rankdata(results_df['LR_pvalue'])
results_df['bh_fdr'] = np.minimum(results_df['LR_pvalue'] * n_tests / ranks, 1.0)
sorted_idx = np.argsort(results_df['LR_pvalue'].values)
bh_vals = results_df['bh_fdr'].values.copy()
for i in range(len(sorted_idx)-2, -1, -1):
    bh_vals[sorted_idx[i]] = min(bh_vals[sorted_idx[i]], bh_vals[sorted_idx[i+1]])
results_df['bh_fdr'] = bh_vals

results_df = results_df.sort_values('LR_pvalue')
results_df.to_csv(os.path.join(OUTPUT_DIR, 'non_african_scan_results.csv'), index=False)

# ── Load descriptions ──────────────────────────────────────────────────────────
try:
    with open(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/new_descriptions.json'), 'r') as f:
        descriptions = json.load(f)
except:
    descriptions = {}

def get_desc(code):
    if code in descriptions:
        val = descriptions[code]
        if isinstance(val, dict):
            return val.get('name', '')[:60]
        return str(val)[:60]
    base = code.rsplit('_', 1)[0] if '_' in code else code
    if base in descriptions:
        val = descriptions[base]
        if isinstance(val, dict):
            return val.get('name', '')[:60]
        return str(val)[:60]
    return ''

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("NON-AFRICAN SUBSET SCAN SUMMARY")
print("="*70)

sig_bonf = (results_df['bonferroni_p'] < 0.05).sum()
sig_fdr = (results_df['bh_fdr'] < 0.05).sum()
sig_nominal = (results_df['LR_pvalue'] < 0.05).sum()

pos_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'POSITIVE')).sum()
neg_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'NEGATIVE')).sum()
pos_fdr = ((results_df['bh_fdr'] < 0.05) & (results_df['direction'] == 'POSITIVE')).sum()
neg_fdr = ((results_df['bh_fdr'] < 0.05) & (results_df['direction'] == 'NEGATIVE')).sum()

print(f"Motifs tested: {n_tests}")
print(f"Expected false positives at p<0.05: {n_tests * 0.05:.0f}")
print(f"Observed nominal p<0.05: {sig_nominal} ({sig_nominal/n_tests*100:.1f}%)")
print(f"Enrichment ratio: {sig_nominal / (n_tests * 0.05):.2f}x")
print(f"\nSurviving Bonferroni: {sig_bonf} (was 129 in full dataset)")
print(f"  Positive: {pos_bonf}")
print(f"  Negative: {neg_bonf}")
print(f"\nSurviving FDR<0.05: {sig_fdr} (was 352 in full dataset)")
print(f"  Positive: {pos_fdr}")
print(f"  Negative: {neg_fdr}")

# ── Top surviving motifs ───────────────────────────────────────────────────────
print("\n" + "="*70)
print("TOP 20 POSITIVE-DIRECTION MOTIFS (non-African subset)")
print("="*70)
positive = results_df[results_df['direction'] == 'POSITIVE'].head(20)
print(f"{'Rank':<5} {'Motif':<15} {'n':<6} {'OR':<8} {'LR p':<12} {'Bonf':<12} {'FDR':<10} {'Name'}")
print("-" * 110)
for rank, (_, row) in enumerate(positive.iterrows(), 1):
    desc = get_desc(row['motif_code'])
    sig = '***' if row['bonferroni_p'] < 0.001 else '**' if row['bonferroni_p'] < 0.01 else '*' if row['bonferroni_p'] < 0.05 else ''
    print(f"{rank:<5} {row['motif_code']:<15} {int(row['n_present']):<6} {row['admix_OR']:<8.3f} {row['LR_pvalue']:<12.6f} {row['bonferroni_p']:<12.6f} {row['bh_fdr']:<10.6f} {desc} {sig}")

print("\n" + "="*70)
print("TOP 20 NEGATIVE-DIRECTION MOTIFS (non-African subset)")
print("="*70)
negative = results_df[results_df['direction'] == 'NEGATIVE'].sort_values('LR_pvalue').head(20)
print(f"{'Rank':<5} {'Motif':<15} {'n':<6} {'OR':<8} {'LR p':<12} {'Bonf':<12} {'FDR':<10} {'Name'}")
print("-" * 110)
for rank, (_, row) in enumerate(negative.iterrows(), 1):
    desc = get_desc(row['motif_code'])
    sig = '***' if row['bonferroni_p'] < 0.001 else '**' if row['bonferroni_p'] < 0.01 else '*' if row['bonferroni_p'] < 0.05 else ''
    print(f"{rank:<5} {row['motif_code']:<15} {int(row['n_present']):<6} {row['admix_OR']:<8.3f} {row['LR_pvalue']:<12.6f} {row['bonferroni_p']:<12.6f} {row['bh_fdr']:<10.6f} {desc} {sig}")

# ── TARGET MOTIFS ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("TARGET MOTIFS IN NON-AFRICAN SUBSET")
print("="*70)

targets = {
    'i76a_8': 'Snake turns into dragon',
    'b42_2': 'Cosmic hunt',
    'c6d_3': 'Earth-diver',
    'k41_10': 'Thunder vs serpent',
    'i13a_8': 'Horned serpent',
    'i41_3': 'Rainbow serpent',
    'i7_3': 'Cloud serpent',
}

pos_ranked = results_df[results_df['direction'] == 'POSITIVE'].sort_values('LR_pvalue').reset_index(drop=True)
pos_ranked['rank'] = range(1, len(pos_ranked) + 1)
n_positive = len(pos_ranked)

all_ranked = results_df.sort_values('LR_pvalue').reset_index(drop=True)
all_ranked['rank_overall'] = range(1, len(all_ranked) + 1)

for code, name in targets.items():
    all_match = all_ranked[all_ranked['motif_code'] == code]
    pos_match = pos_ranked[pos_ranked['motif_code'] == code]

    if len(all_match) > 0:
        row = all_match.iloc[0]
        print(f"\n{name} ({code}):")
        print(f"  n in non-African subset: {int(row['n_present'])}")
        print(f"  Direction: {row['direction']}")
        print(f"  OR: {row['admix_OR']:.3f}")
        print(f"  LR p: {row['LR_pvalue']:.6f}")
        print(f"  Bonferroni: {row['bonferroni_p']:.6f}")
        print(f"  FDR: {row['bh_fdr']:.6f}")
        if len(pos_match) > 0:
            print(f"  Positive rank: {int(pos_match.iloc[0]['rank'])}/{n_positive}")
        survived = "YES" if row['LR_pvalue'] < 0.05 else "NO"
        print(f"  Survives nominal p<0.05: {survived}")
    else:
        # Check if it was dropped for low n
        n_in_subset = int(df_nonafrica[code].sum()) if code in df_nonafrica.columns else 0
        print(f"\n{name} ({code}): DROPPED (n={n_in_subset} in non-African subset, min={MIN_PRESENT})")

# ── COMPARISON TABLE ───────────────────────────────────────────────────────────
print("\n" + "="*70)
print("COMPARISON: Full Dataset vs Non-African Subset")
print("="*70)

# Load full scan results
full_results = pd.read_csv(os.path.join(OUTPUT_DIR, 'full_scan_results.csv'))

print(f"\n{'Metric':<45} {'Full':<15} {'Non-African':<15}")
print("-" * 75)
print(f"{'Traditions':<45} {len(df):<15} {len(df_nonafrica):<15}")
print(f"{'Motifs tested':<45} {len(full_results):<15} {len(results_df):<15}")
print(f"{'Bonferroni survivors':<45} {(full_results['bonferroni_p'] < 0.05).sum():<15} {sig_bonf:<15}")
print(f"{'FDR survivors':<45} {(full_results['bh_fdr'] < 0.05).sum():<15} {sig_fdr:<15}")
print(f"{'Nominal p<0.05':<45} {(full_results['LR_pvalue'] < 0.05).sum():<15} {sig_nominal:<15}")
exp_full = len(full_results) * 0.05
exp_sub = n_tests * 0.05
print(f"{'Expected false positives':<45} {exp_full:<15.0f} {exp_sub:<15.0f}")
full_nom = (full_results['LR_pvalue'] < 0.05).sum()
print(f"{'Enrichment ratio':<45} {full_nom/exp_full:<15.2f} {sig_nominal/exp_sub:<15.2f}")

print("\nDone.")
