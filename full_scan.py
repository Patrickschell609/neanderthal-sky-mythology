#!/usr/bin/env python3
"""
Full 2,138-motif scan: Logistic regression for each motif
Motif ~ Admixture + |Latitude| + Longitude
Ranks all motifs by admixture effect after geographic controls.

Ghost + Claude, March 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/oday/Desktop/neanderthal-myth-paper'
OUTPUT_DIR = os.path.join(DATA_DIR, 'eyeball-results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load full Berezkin matrix ──────────────────────────────────────────────────
print("Loading full Berezkin matrix (926 x 2138)...")
df = pd.read_csv(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/berezkin_new.csv'),
                 sep='\t', low_memory=False)

meta_cols = ['idn', 'groups', 'latit', 'longit', 'sum', 'cosm_mot', 'areas1', 'AREA2', 'areas3', 'lang1', 'lang2', 'lang3']
motif_cols = [c for c in df.columns if c not in meta_cols]
print(f"  {len(motif_cols)} motifs, {len(df)} traditions")

# ── Load SGDP for nearest-neighbor admixture ───────────────────────────────────
print("Loading SGDP populations...")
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

# Vectorized nearest-neighbor assignment
print("Assigning admixture via nearest SGDP population...")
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

# ── Prepare predictors ─────────────────────────────────────────────────────────
X = df[['latit', 'longit', 'neanderthal_pct']].copy()
X['abs_lat'] = X['latit'].abs()
X_geo = X[['abs_lat', 'longit']].values
X_full = X[['abs_lat', 'longit', 'neanderthal_pct']].values

scaler_geo = StandardScaler()
scaler_full = StandardScaler()
X_geo_s = scaler_geo.fit_transform(X_geo)
X_full_s = scaler_full.fit_transform(X_full)

# ── Scan all motifs ────────────────────────────────────────────────────────────
print(f"\nScanning {len(motif_cols)} motifs...")
MIN_PRESENT = 10  # minimum traditions for inclusion

results = []
total = len(motif_cols)

for i, col in enumerate(motif_cols):
    if (i+1) % 200 == 0:
        print(f"  {i+1}/{total}...", flush=True)

    y = df[col].values
    n_present = y.sum()

    if n_present < MIN_PRESENT or n_present > (len(df) - MIN_PRESENT):
        continue  # skip too rare or too common

    try:
        # Geography-only model
        lr_geo = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
        lr_geo.fit(X_geo_s, y)
        prob_geo = lr_geo.predict_proba(X_geo_s)
        ll_geo = np.sum(y * np.log(prob_geo[:, 1] + 1e-15) +
                        (1-y) * np.log(prob_geo[:, 0] + 1e-15))

        # Geography + admixture model
        lr_full = LogisticRegression(max_iter=1000, penalty=None, solver='lbfgs')
        lr_full.fit(X_full_s, y)
        prob_full = lr_full.predict_proba(X_full_s)
        ll_full = np.sum(y * np.log(prob_full[:, 1] + 1e-15) +
                         (1-y) * np.log(prob_full[:, 0] + 1e-15))

        # Likelihood ratio test
        lr_stat = 2 * (ll_full - ll_geo)
        lr_pval = stats.chi2.sf(lr_stat, df=1) if lr_stat > 0 else 1.0

        # Admixture coefficient and OR
        admix_coef = lr_full.coef_[0][2]
        admix_OR = np.exp(admix_coef)

        # Simple point-biserial for comparison
        pb_r, pb_p = stats.pointbiserialr(y, df['neanderthal_pct'].values)

        results.append({
            'motif_code': col,
            'n_present': int(n_present),
            'admix_coef': admix_coef,
            'admix_OR': admix_OR,
            'LR_chi2': lr_stat,
            'LR_pvalue': lr_pval,
            'raw_r': pb_r,
            'raw_p': pb_p,
            'direction': 'POSITIVE' if admix_coef > 0 else 'NEGATIVE',
        })

    except Exception as e:
        pass  # convergence failures on degenerate data

print(f"\nMotifs tested: {len(results)} (of {total} total, {total - len(results)} skipped)")

# ── Results ────────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)

# Bonferroni correction
n_tests = len(results_df)
results_df['bonferroni_p'] = np.minimum(results_df['LR_pvalue'] * n_tests, 1.0)

# BH (Benjamini-Hochberg) FDR correction
from scipy.stats import rankdata
ranks = rankdata(results_df['LR_pvalue'])
results_df['bh_fdr'] = np.minimum(results_df['LR_pvalue'] * n_tests / ranks, 1.0)
# Enforce monotonicity
sorted_idx = np.argsort(results_df['LR_pvalue'].values)
bh_vals = results_df['bh_fdr'].values.copy()
for i in range(len(sorted_idx)-2, -1, -1):
    bh_vals[sorted_idx[i]] = min(bh_vals[sorted_idx[i]], bh_vals[sorted_idx[i+1]])
results_df['bh_fdr'] = bh_vals

# Sort by admixture effect (positive = higher admixture predicts presence)
results_df = results_df.sort_values('LR_pvalue')

# Save full results
results_df.to_csv(os.path.join(OUTPUT_DIR, 'full_scan_results.csv'), index=False)

# ── Load motif descriptions ───────────────────────────────────────────────────
try:
    with open(os.path.join(DATA_DIR, 'berezkin-data/mythology-queries/data/new_descriptions.json'), 'r') as f:
        descriptions = json.load(f)
    print(f"\nLoaded {len(descriptions)} motif descriptions")
except:
    descriptions = {}
    print("\nCould not load motif descriptions")

def get_desc(code):
    """Look up motif description."""
    # Try exact match
    if code in descriptions:
        val = descriptions[code]
        return str(val)[:80] if val else ''
    # Try without trailing number after underscore
    base = code.rsplit('_', 1)[0] if '_' in code else code
    if base in descriptions:
        val = descriptions[base]
        return str(val)[:80] if val else ''
    return ''

# ── Print Top Results ──────────────────────────────────────────────────────────
print("\n" + "="*90)
print("TOP 30 MOTIFS: Admixture adds to geography (POSITIVE direction, ranked by p-value)")
print("="*90)
positive = results_df[results_df['direction'] == 'POSITIVE'].head(30)
print(f"{'Rank':<5} {'Motif':<15} {'n':<6} {'OR':<8} {'LR p':<12} {'Bonf p':<12} {'FDR':<10} {'Description'}")
print("-" * 120)
for rank, (_, row) in enumerate(positive.iterrows(), 1):
    desc = get_desc(row['motif_code'])
    sig = '***' if row['bonferroni_p'] < 0.001 else '**' if row['bonferroni_p'] < 0.01 else '*' if row['bonferroni_p'] < 0.05 else 'ns' if row['bonferroni_p'] < 1 else ''
    print(f"{rank:<5} {row['motif_code']:<15} {int(row['n_present']):<6} {row['admix_OR']:<8.3f} {row['LR_pvalue']:<12.6f} {row['bonferroni_p']:<12.6f} {row['bh_fdr']:<10.6f} {desc} {sig}")

print("\n" + "="*90)
print("TOP 30 MOTIFS: Admixture adds to geography (NEGATIVE direction)")
print("="*90)
negative = results_df[results_df['direction'] == 'NEGATIVE'].sort_values('LR_pvalue').head(30)
print(f"{'Rank':<5} {'Motif':<15} {'n':<6} {'OR':<8} {'LR p':<12} {'Bonf p':<12} {'FDR':<10} {'Description'}")
print("-" * 120)
for rank, (_, row) in enumerate(negative.iterrows(), 1):
    desc = get_desc(row['motif_code'])
    sig = '***' if row['bonferroni_p'] < 0.001 else '**' if row['bonferroni_p'] < 0.01 else '*' if row['bonferroni_p'] < 0.05 else 'ns' if row['bonferroni_p'] < 1 else ''
    print(f"{rank:<5} {row['motif_code']:<15} {int(row['n_present']):<6} {row['admix_OR']:<8.3f} {row['LR_pvalue']:<12.6f} {row['bonferroni_p']:<12.6f} {row['bh_fdr']:<10.6f} {desc} {sig}")

# ── Where do our target motifs rank? ───────────────────────────────────────────
print("\n" + "="*90)
print("WHERE DO OUR HYPOTHESIS MOTIFS RANK?")
print("="*90)

targets = {
    'i76a_8': 'Snake turns into dragon',
    'b42_2': 'Cosmic hunt',
    'c6d_3': 'Earth-diver',
    'k41_10': 'Thunder vs serpent',
    'i13a_8': 'Horned serpent',
    'i41_3': 'Rainbow serpent',
    'i7_3': 'Cloud serpent',
}

# Rank all motifs by LR p-value within positive direction
pos_ranked = results_df[results_df['direction'] == 'POSITIVE'].sort_values('LR_pvalue').reset_index(drop=True)
pos_ranked['rank'] = range(1, len(pos_ranked) + 1)
n_positive = len(pos_ranked)

# Also rank by absolute effect
all_ranked = results_df.sort_values('LR_pvalue').reset_index(drop=True)
all_ranked['rank_overall'] = range(1, len(all_ranked) + 1)
n_total = len(all_ranked)

for code, name in targets.items():
    # Find in positive ranking
    pos_match = pos_ranked[pos_ranked['motif_code'] == code]
    all_match = all_ranked[all_ranked['motif_code'] == code]

    if len(all_match) > 0:
        row = all_match.iloc[0]
        pos_rank = pos_match.iloc[0]['rank'] if len(pos_match) > 0 else 'N/A (negative)'
        print(f"\n{name} ({code}):")
        print(f"  Overall rank: {int(row['rank_overall'])}/{n_total}")
        print(f"  Positive-direction rank: {pos_rank}/{n_positive}" if isinstance(pos_rank, (int, np.integer)) else f"  Direction: NEGATIVE (geography explains better than admixture)")
        print(f"  OR: {row['admix_OR']:.3f}, LR p: {row['LR_pvalue']:.6f}, Bonferroni: {row['bonferroni_p']:.6f}, FDR: {row['bh_fdr']:.6f}")
    else:
        print(f"\n{name} ({code}): NOT FOUND (likely n<10)")

# ── Summary Statistics ─────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SCAN SUMMARY")
print("="*90)
print(f"Total motifs scanned: {n_total}")
print(f"Positive admixture direction: {n_positive}")
print(f"Negative admixture direction: {n_total - n_positive}")

sig_bonf = (results_df['bonferroni_p'] < 0.05).sum()
sig_fdr = (results_df['bh_fdr'] < 0.05).sum()
sig_nominal = (results_df['LR_pvalue'] < 0.05).sum()

print(f"\nSignificant at nominal p<0.05: {sig_nominal} ({sig_nominal/n_total*100:.1f}%)")
print(f"Significant after Bonferroni: {sig_bonf}")
print(f"Significant after BH FDR<0.05: {sig_fdr}")

pos_sig_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'POSITIVE')).sum()
pos_sig_fdr = ((results_df['bh_fdr'] < 0.05) & (results_df['direction'] == 'POSITIVE')).sum()
neg_sig_bonf = ((results_df['bonferroni_p'] < 0.05) & (results_df['direction'] == 'NEGATIVE')).sum()
neg_sig_fdr = ((results_df['bh_fdr'] < 0.05) & (results_df['direction'] == 'NEGATIVE')).sum()

print(f"\nPositive (admixture predicts presence) surviving Bonferroni: {pos_sig_bonf}")
print(f"Positive surviving FDR: {pos_sig_fdr}")
print(f"Negative (admixture predicts absence) surviving Bonferroni: {neg_sig_bonf}")
print(f"Negative surviving FDR: {neg_sig_fdr}")

# Expected false positives at 5%
print(f"\nExpected false positives at p<0.05 by chance: {n_total * 0.05:.0f}")
print(f"Observed nominal p<0.05: {sig_nominal}")
print(f"Enrichment ratio: {sig_nominal / (n_total * 0.05):.2f}x")

# ── Volcano Plot ───────────────────────────────────────────────────────────────
print("\nGenerating volcano plot...")
fig, ax = plt.subplots(figsize=(14, 8))

x = np.log2(results_df['admix_OR'].values)
y = -np.log10(results_df['LR_pvalue'].values + 1e-15)

# Color: red if Bonferroni significant, orange if FDR significant, gray otherwise
colors = np.array(['#cccccc'] * len(results_df))
colors[results_df['bh_fdr'].values < 0.05] = '#e67e22'
colors[results_df['bonferroni_p'].values < 0.05] = '#e74c3c'

# Size by n
sizes = np.clip(results_df['n_present'].values / 5, 3, 30)

ax.scatter(x, y, c=colors, s=sizes, alpha=0.5, edgecolors='none')

# Label our target motifs
for code, name in targets.items():
    match = results_df[results_df['motif_code'] == code]
    if len(match) > 0:
        row = match.iloc[0]
        px = np.log2(row['admix_OR'])
        py = -np.log10(row['LR_pvalue'] + 1e-15)
        ax.annotate(name, (px, py), fontsize=8, fontweight='bold',
                   ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

# Significance lines
bonf_line = -np.log10(0.05 / n_total)
fdr_line = -np.log10(0.05)  # approximate
ax.axhline(y=bonf_line, color='red', linestyle='--', linewidth=0.8, alpha=0.5, label=f'Bonferroni (p={0.05/n_total:.2e})')
ax.axhline(y=fdr_line, color='orange', linestyle='--', linewidth=0.8, alpha=0.5, label='Nominal p=0.05')
ax.axvline(x=0, color='black', linewidth=0.5)

ax.set_xlabel('log2(Odds Ratio) - Admixture Effect', fontsize=12)
ax.set_ylabel('-log10(p-value) - Likelihood Ratio Test', fontsize=12)
ax.set_title('Volcano Plot: All 2,138 Motifs\nAdmixture Effect After Controlling for Geography', fontsize=14, fontweight='bold')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'volcano_full_scan.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {OUTPUT_DIR}/volcano_full_scan.png")

print("\nDone. Full results: eyeball-results/full_scan_results.csv")
