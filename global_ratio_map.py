#!/usr/bin/env python3
"""
Option B: Score ALL 926 Berezkin traditions on observation/narration ratio.
Produces a global map of deep-substrate preservation.

For each tradition:
- Count how many positive-Bonferroni motifs (deep observation layer) are present
- Count how many negative-Bonferroni motifs (Belt narration layer) are present
- Compute ratio = pos / neg (higher = more deep substrate preserved)

Output: CSV sorted by ratio, plus summary statistics by region.
"""

import pandas as pd
import numpy as np
import json

# Load Berezkin data
df = pd.read_csv('berezkin-data/mythology-queries/data/berezkin_new.csv', sep='\t', low_memory=False)
print(f"Loaded {len(df)} traditions, {len(df.columns)} columns")

# Load definitive scan results
scan = pd.read_csv('eyeball-results/iasi_measured_scan_results.csv')

# Get positive and negative Bonferroni sets
pos_bonf = set(scan[(scan['direction'] == 'POSITIVE') & (scan['bonferroni_p'] < 0.05)]['motif_code'].values)
neg_bonf = set(scan[(scan['direction'] == 'NEGATIVE') & (scan['bonferroni_p'] < 0.05)]['motif_code'].values)
print(f"Positive Bonferroni motifs: {len(pos_bonf)}")
print(f"Negative Bonferroni motifs: {len(neg_bonf)}")

# Motif columns start at index 12
motif_start = 12
motif_cols = df.columns[motif_start:]

# Score every tradition
results = []
for idx in range(len(df)):
    row = df.iloc[idx]
    name = str(row['groups'])
    lat = row['latit'] if pd.notna(row['latit']) else None
    lon = row['longit'] if pd.notna(row['longit']) else None
    lang1 = str(row['lang1']) if pd.notna(row['lang1']) else ''
    area = str(row['areas1']) if pd.notna(row['areas1']) else ''

    # Find present motifs
    present = set()
    for col in motif_cols:
        val = row[col]
        try:
            if float(val) > 0:
                present.add(col)
        except (ValueError, TypeError):
            pass

    total = len(present)
    pos_count = len(present & pos_bonf)
    neg_count = len(present & neg_bonf)

    ratio = pos_count / neg_count if neg_count > 0 else (float('inf') if pos_count > 0 else 0.0)
    deep_pct = (pos_count / total * 100) if total > 0 else 0.0
    belt_pct = (neg_count / total * 100) if total > 0 else 0.0

    results.append({
        'row_idx': idx,
        'tradition': name,
        'latitude': lat,
        'longitude': lon,
        'language_family': lang1,
        'area': area,
        'total_motifs': total,
        'pos_bonf': pos_count,
        'neg_bonf': neg_count,
        'ratio': ratio,
        'deep_pct': deep_pct,
        'belt_pct': belt_pct,
    })

res_df = pd.DataFrame(results)

# Filter out traditions with very few motifs (noise)
res_df_filtered = res_df[res_df['total_motifs'] >= 10].copy()
print(f"\nTraditions with >= 10 motifs: {len(res_df_filtered)} of {len(res_df)}")

# Sort by ratio descending
res_df_filtered = res_df_filtered.sort_values('ratio', ascending=False)

# Save full results
res_df.to_csv('eyeball-results/global_ratio_all_926.csv', index=False)
res_df_filtered.to_csv('eyeball-results/global_ratio_filtered.csv', index=False)

# === TOP 50: Most deep substrate preserved ===
print(f"\n{'='*120}")
print(f"TOP 50 TRADITIONS BY DEEP SUBSTRATE PRESERVATION (ratio = pos_bonf / neg_bonf)")
print(f"{'='*120}")
print(f"{'Tradition':<45} {'Area':<20} {'Lang':<15} {'Lat':>6} {'Lon':>7} {'Total':>6} {'Pos':>4} {'Neg':>4} {'Ratio':>8} {'Deep%':>6}")
print('-' * 130)

for _, row in res_df_filtered.head(50).iterrows():
    r = row['ratio']
    r_str = f"{r:.3f}" if r != float('inf') else "INF"
    print(f"{str(row['tradition'])[:44]:<45} {str(row['area'])[:19]:<20} {str(row['language_family'])[:14]:<15} "
          f"{row['latitude']:>6.1f} {row['longitude']:>7.1f} {row['total_motifs']:>6} {row['pos_bonf']:>4} {row['neg_bonf']:>4} {r_str:>8} {row['deep_pct']:>5.1f}%")

# === BOTTOM 50: Most overwritten ===
print(f"\n{'='*120}")
print(f"BOTTOM 50 TRADITIONS BY DEEP SUBSTRATE (most overwritten)")
print(f"{'='*120}")
print(f"{'Tradition':<45} {'Area':<20} {'Lang':<15} {'Lat':>6} {'Lon':>7} {'Total':>6} {'Pos':>4} {'Neg':>4} {'Ratio':>8} {'Belt%':>6}")
print('-' * 130)

bottom = res_df_filtered.sort_values('ratio', ascending=True).head(50)
for _, row in bottom.iterrows():
    r = row['ratio']
    r_str = f"{r:.3f}" if r != float('inf') else "INF"
    print(f"{str(row['tradition'])[:44]:<45} {str(row['area'])[:19]:<20} {str(row['language_family'])[:14]:<15} "
          f"{row['latitude']:>6.1f} {row['longitude']:>7.1f} {row['total_motifs']:>6} {row['pos_bonf']:>4} {row['neg_bonf']:>4} {r_str:>8} {row['belt_pct']:>5.1f}%")

# === SUMMARY BY AREA ===
print(f"\n{'='*120}")
print(f"SUMMARY BY GEOGRAPHIC AREA")
print(f"{'='*120}")

area_stats = res_df_filtered.groupby('area').agg({
    'ratio': ['mean', 'median', 'count'],
    'pos_bonf': 'mean',
    'neg_bonf': 'mean',
    'deep_pct': 'mean',
    'belt_pct': 'mean',
}).round(3)

# Flatten columns
area_stats.columns = ['mean_ratio', 'median_ratio', 'n_traditions', 'mean_pos', 'mean_neg', 'mean_deep_pct', 'mean_belt_pct']

# Handle inf in mean ratio - replace with large number for sorting
for idx in area_stats.index:
    vals = res_df_filtered[res_df_filtered['area'] == idx]['ratio'].replace([np.inf], np.nan)
    area_stats.loc[idx, 'mean_ratio'] = vals.mean()
    area_stats.loc[idx, 'median_ratio'] = vals.median()

area_stats = area_stats.sort_values('median_ratio', ascending=False)

print(f"{'Area':<30} {'N':>4} {'Mean Ratio':>10} {'Med Ratio':>10} {'Mean Pos':>9} {'Mean Neg':>9} {'Deep%':>7} {'Belt%':>7}")
print('-' * 100)
for area, row in area_stats.iterrows():
    mr = f"{row['mean_ratio']:.3f}" if pd.notna(row['mean_ratio']) else "N/A"
    medr = f"{row['median_ratio']:.3f}" if pd.notna(row['median_ratio']) else "N/A"
    print(f"{str(area)[:29]:<30} {int(row['n_traditions']):>4} {mr:>10} {medr:>10} {row['mean_pos']:>9.1f} {row['mean_neg']:>9.1f} {row['mean_deep_pct']:>6.1f}% {row['mean_belt_pct']:>6.1f}%")

# === SUMMARY BY LANGUAGE FAMILY ===
print(f"\n{'='*120}")
print(f"SUMMARY BY LANGUAGE FAMILY (families with >= 5 traditions)")
print(f"{'='*120}")

lang_stats = res_df_filtered.groupby('language_family').agg({
    'ratio': ['mean', 'median', 'count'],
    'pos_bonf': 'mean',
    'neg_bonf': 'mean',
}).round(3)
lang_stats.columns = ['mean_ratio', 'median_ratio', 'n', 'mean_pos', 'mean_neg']

for idx in lang_stats.index:
    vals = res_df_filtered[res_df_filtered['language_family'] == idx]['ratio'].replace([np.inf], np.nan)
    lang_stats.loc[idx, 'mean_ratio'] = vals.mean()
    lang_stats.loc[idx, 'median_ratio'] = vals.median()

lang_stats = lang_stats[lang_stats['n'] >= 5].sort_values('median_ratio', ascending=False)

print(f"{'Language Family':<25} {'N':>4} {'Mean Ratio':>10} {'Med Ratio':>10} {'Mean Pos':>9} {'Mean Neg':>9}")
print('-' * 80)
for lang, row in lang_stats.iterrows():
    mr = f"{row['mean_ratio']:.3f}" if pd.notna(row['mean_ratio']) else "N/A"
    medr = f"{row['median_ratio']:.3f}" if pd.notna(row['median_ratio']) else "N/A"
    print(f"{str(lang)[:24]:<25} {int(row['n']):>4} {mr:>10} {medr:>10} {row['mean_pos']:>9.1f} {row['mean_neg']:>9.1f}")

# === KEY FINDING: Belt vs non-Belt distribution ===
print(f"\n{'='*120}")
print(f"BELT vs NON-BELT DISTRIBUTION")
print(f"{'='*120}")

# Define Belt roughly: longitude -30 to +120, not in Americas/Pacific
belt_mask = (res_df_filtered['longitude'] >= -30) & (res_df_filtered['longitude'] <= 120) & \
            (~res_df_filtered['area'].str.contains('America|Oceania|Australi', case=False, na=False))
nonbelt_mask = ~belt_mask

belt_data = res_df_filtered[belt_mask]
nonbelt_data = res_df_filtered[nonbelt_mask]

belt_ratios = belt_data['ratio'].replace([np.inf], np.nan)
nonbelt_ratios = nonbelt_data['ratio'].replace([np.inf], np.nan)

print(f"Belt traditions: {len(belt_data)}")
print(f"  Mean ratio: {belt_ratios.mean():.3f}")
print(f"  Median ratio: {belt_ratios.median():.3f}")
print(f"  Mean pos Bonf: {belt_data['pos_bonf'].mean():.1f}")
print(f"  Mean neg Bonf: {belt_data['neg_bonf'].mean():.1f}")
print(f"  Traditions with ratio=0: {(belt_data['ratio'] == 0).sum()}")
print(f"\nNon-Belt traditions: {len(nonbelt_data)}")
print(f"  Mean ratio: {nonbelt_ratios.mean():.3f}")
print(f"  Median ratio: {nonbelt_ratios.median():.3f}")
print(f"  Mean pos Bonf: {nonbelt_data['pos_bonf'].mean():.1f}")
print(f"  Mean neg Bonf: {nonbelt_data['neg_bonf'].mean():.1f}")
print(f"  Traditions with ratio=inf: {(nonbelt_data['ratio'] == float('inf')).sum()}")

# Mann-Whitney U test
from scipy import stats
u_stat, u_p = stats.mannwhitneyu(
    belt_ratios.dropna().values,
    nonbelt_ratios.dropna().values,
    alternative='two-sided'
)
print(f"\nMann-Whitney U test: U={u_stat:.0f}, p={u_p:.2e}")

# === Latitude bands ===
print(f"\n{'='*120}")
print(f"RATIO BY LATITUDE BAND (10-degree bins)")
print(f"{'='*120}")

res_df_filtered['lat_band'] = (res_df_filtered['latitude'] // 10 * 10).astype(int)
lat_stats = res_df_filtered.groupby('lat_band').agg({
    'ratio': lambda x: x.replace([np.inf], np.nan).median(),
    'tradition': 'count',
    'pos_bonf': 'mean',
    'neg_bonf': 'mean',
}).round(3)
lat_stats.columns = ['median_ratio', 'n', 'mean_pos', 'mean_neg']

print(f"{'Lat Band':>10} {'N':>4} {'Med Ratio':>10} {'Mean Pos':>9} {'Mean Neg':>9}")
print('-' * 50)
for band, row in lat_stats.iterrows():
    mr = f"{row['median_ratio']:.3f}" if pd.notna(row['median_ratio']) else "N/A"
    print(f"{band:>10} {int(row['n']):>4} {mr:>10} {row['mean_pos']:>9.1f} {row['mean_neg']:>9.1f}")

print("\nDone. Results saved to eyeball-results/global_ratio_all_926.csv and global_ratio_filtered.csv")
