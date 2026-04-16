#!/usr/bin/env python3
"""
Neanderthal Cultural Admixture in the Mythological Record: Eyeball Test
=======================================================================
Overlay Berezkin motif distributions against Neanderthal admixture gradient.
Three visualizations per motif + statistical correlation.

Ghost + Claude, March 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from scipy import stats
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = '/home/oday/Desktop/neanderthal-myth-paper'
BEREZKIN_CSV = os.path.join(DATA_DIR, 'berezkin-data/key-motifs-subset.csv')
ADMIXTURE_CSV = os.path.join(DATA_DIR, 'admixture-data/population_admixture_table.csv')
OUTPUT_DIR = os.path.join(DATA_DIR, 'eyeball-results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load Data ──────────────────────────────────────────────────────────────────
print("Loading Berezkin motif data...")
motifs = pd.read_csv(BEREZKIN_CSV)
print(f"  {len(motifs)} traditions, {motifs.shape[1]} columns")

print("Loading admixture data...")
admix = pd.read_csv(ADMIXTURE_CSV)
print(f"  {len(admix)} populations")

# ── Assign Neanderthal admixture to each tradition by geography ────────────────
# Use midpoint of Neanderthal % range per broad region
# Map each tradition's lat/lon to the nearest admixture region

def assign_admixture(lat, lon):
    """Assign Neanderthal admixture estimate based on geographic coordinates.
    Returns midpoint of range for the region."""

    # Sub-Saharan Africa
    if lat < 15 and -20 < lon < 55 and lat > -40:
        return 0.15  # 0.0-0.3%

    # North Africa
    if 15 <= lat < 37 and -20 < lon < 45:
        return 1.5   # 1.0-2.0%

    # Middle East
    if 15 <= lat < 40 and 30 < lon < 65:
        return 1.85  # 1.5-2.2%

    # Europe
    if 35 <= lat < 72 and -25 < lon < 45:
        return 2.1   # 1.8-2.4%

    # South Asia
    if 5 <= lat < 38 and 65 <= lon < 98:
        return 1.8   # 1.5-2.1%

    # Central Asia / Siberia
    if lat >= 40 and 45 <= lon < 120:
        return 2.3   # 2.0-2.6%

    # East Asia
    if lat < 55 and 98 <= lon < 150:
        return 2.45  # 2.3-2.6%

    # Southeast Asia (mainland + islands, excluding Melanesia/Papua)
    if -10 < lat < 25 and 95 < lon < 150:
        return 2.0   # interpolation

    # Japan
    if 30 < lat < 46 and 128 < lon < 146:
        return 2.45  # same as East Asia

    # Aboriginal Australia
    if -45 < lat < -10 and 110 < lon < 155:
        return 2.3   # 1.1-3.5% (wide range, use ~midpoint)

    # Melanesia / Papua
    if -12 < lat < 0 and 140 < lon < 175:
        return 2.25  # ~2.0-2.5% Neanderthal (+ high Denisovan)

    # Polynesia / Pacific
    if -25 < lat < 25 and lon > 155:
        return 1.5   # estimated, mixed

    # North America (Native)
    if lat > 25 and -170 < lon < -50:
        return 1.9   # 1.4-2.4%

    # Central America
    if 7 < lat <= 25 and -120 < lon < -60:
        return 1.5   # 1.0-2.0%

    # South America
    if lat <= 7 and -85 < lon < -30:
        return 1.9   # 1.5-2.4%

    # Arctic
    if lat >= 60 and lon < -50:
        return 2.0   # Inuit/Na-Dene

    # Default fallback
    return 1.5

# Apply admixture assignment
motifs['neanderthal_pct'] = motifs.apply(lambda r: assign_admixture(r['lat'], r['lon']), axis=1)

# ── Define key motifs to test ──────────────────────────────────────────────────
# Motif column names from the CSV header
KEY_MOTIFS = {
    'Snake turns into dragon (i76a_8)': 'Snake turns into dragon (i76a_8)',
    'Cosmic hunt (b42_2)': 'Cosmic hunt (b42_2)',
    'Earth-diver (c6d_3)': 'Earth-diver (c6d_3)',
    'Thunder against serpent (k41_10)': 'Thunder against serpent (k41_10)',
    'Horned serpent (i13a_8)': 'Horned serpent (i13a_8)',
    'Rainbow serpent (i41_3)': 'Rainbow serpent (i41_3)',
    'Lightning serpent (i7a_3)': 'Lightning serpent (i7a_3)',
    'Cloud serpent (i7_3)': 'Cloud serpent (i7_3)',
}

# ── Statistical Tests ──────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STATISTICAL RESULTS: Motif Presence vs Neanderthal Admixture %")
print("="*70)

results = []
for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        print(f"  SKIP: {col} not found in data")
        continue

    present = motifs[motifs[col] == 1]['neanderthal_pct']
    absent = motifs[motifs[col] == 0]['neanderthal_pct']

    if len(present) < 3:
        print(f"\n{label}: Only {len(present)} traditions have this motif (too few)")
        results.append({
            'motif': label, 'n_present': len(present), 'n_absent': len(absent),
            'mean_present': present.mean() if len(present) > 0 else np.nan,
            'mean_absent': absent.mean(),
            'mann_whitney_U': np.nan, 'p_value': np.nan,
            'point_biserial_r': np.nan, 'pb_p_value': np.nan,
        })
        continue

    # Mann-Whitney U test (non-parametric, doesn't assume normal distribution)
    U, mw_p = stats.mannwhitneyu(present, absent, alternative='two-sided')

    # Point-biserial correlation
    pb_r, pb_p = stats.pointbiserialr(motifs[col], motifs['neanderthal_pct'])

    results.append({
        'motif': label,
        'n_present': len(present),
        'n_absent': len(absent),
        'mean_present': present.mean(),
        'mean_absent': absent.mean(),
        'diff': present.mean() - absent.mean(),
        'mann_whitney_U': U,
        'p_value': mw_p,
        'point_biserial_r': pb_r,
        'pb_p_value': pb_p,
    })

    print(f"\n{label}")
    print(f"  Present in: {len(present)} traditions | Absent in: {len(absent)}")
    print(f"  Mean admixture (present): {present.mean():.3f}%")
    print(f"  Mean admixture (absent):  {absent.mean():.3f}%")
    print(f"  Difference: {present.mean() - absent.mean():+.3f}%")
    print(f"  Mann-Whitney U: {U:.0f}, p = {mw_p:.6f} {'***' if mw_p < 0.001 else '**' if mw_p < 0.01 else '*' if mw_p < 0.05 else 'ns'}")
    print(f"  Point-biserial r: {pb_r:.4f}, p = {pb_p:.6f}")

# Save results table
results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUTPUT_DIR, 'statistical_results.csv'), index=False)
print(f"\nResults saved to {OUTPUT_DIR}/statistical_results.csv")

# ── Latitude Control ───────────────────────────────────────────────────────────
print("\n" + "="*70)
print("LATITUDE CONTROL: Is it admixture or just latitude?")
print("="*70)

for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        continue
    present = motifs[motifs[col] == 1]
    if len(present) < 3:
        continue

    # Correlation with absolute latitude
    lat_r, lat_p = stats.pointbiserialr(motifs[col], motifs['lat'].abs())

    # Partial correlation: admixture controlling for latitude
    # Using residuals method
    from sklearn.linear_model import LinearRegression

    X_lat = motifs['lat'].abs().values.reshape(-1, 1)
    y_admix = motifs['neanderthal_pct'].values

    # Residualize admixture on latitude
    reg = LinearRegression().fit(X_lat, y_admix)
    admix_resid = y_admix - reg.predict(X_lat)

    # Correlation of motif with admixture residuals (admixture after removing latitude effect)
    partial_r, partial_p = stats.pointbiserialr(motifs[col], admix_resid)

    print(f"\n{label}")
    print(f"  Correlation with |latitude|:    r = {lat_r:.4f}, p = {lat_p:.6f}")
    print(f"  Correlation with admixture:     r = {results_df[results_df['motif']==label]['point_biserial_r'].values[0]:.4f}")
    print(f"  Partial (admixture|latitude):   r = {partial_r:.4f}, p = {partial_p:.6f}")
    if abs(partial_r) > abs(lat_r):
        print(f"  >> ADMIXTURE explains more than latitude alone")
    else:
        print(f"  >> Latitude may be confounding the admixture signal")

# ── World Map Visualizations ───────────────────────────────────────────────────
print("\n" + "="*70)
print("GENERATING MAPS...")
print("="*70)

# Color scheme for admixture zones
admix_cmap = plt.cm.YlOrRd

def make_motif_map(motif_label, motif_col, filename):
    """Generate a world map showing motif distribution overlaid on admixture gradient."""
    fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor='#f0f0f0', edgecolor='none')
    ax.add_feature(cfeature.OCEAN, facecolor='#d4e6f1')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, color='gray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, color='gray', linestyle=':')

    # Plot ALL traditions as background dots, colored by admixture
    absent = motifs[motifs[motif_col] == 0]
    present = motifs[motifs[motif_col] == 1]

    # Background: all traditions without motif (small, gray, transparent)
    ax.scatter(
        absent['lon'].values, absent['lat'].values,
        transform=ccrs.PlateCarree(),
        c=absent['neanderthal_pct'].values,
        cmap=admix_cmap, vmin=0, vmax=3,
        s=8, alpha=0.25, zorder=2,
        edgecolors='none'
    )

    # Foreground: traditions WITH the motif (large, bold, black edge)
    sc = ax.scatter(
        present['lon'].values, present['lat'].values,
        transform=ccrs.PlateCarree(),
        c=present['neanderthal_pct'].values,
        cmap=admix_cmap, vmin=0, vmax=3,
        s=80, alpha=0.9, zorder=3,
        edgecolors='black', linewidth=0.8
    )

    # Colorbar
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', pad=0.05,
                        fraction=0.03, aspect=40)
    cbar.set_label('Estimated Neanderthal Admixture (%)', fontsize=11)

    # Stats annotation
    n = len(present)
    mean_admix = present['neanderthal_pct'].mean() if n > 0 else 0
    r_val = results_df[results_df['motif']==motif_label]
    if len(r_val) > 0 and not np.isnan(r_val['point_biserial_r'].values[0]):
        r = r_val['point_biserial_r'].values[0]
        p = r_val['pb_p_value'].values[0]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        stats_text = f"n={n} traditions | Mean admixture: {mean_admix:.2f}% | r={r:.3f}, p={p:.4f} {sig}"
    else:
        stats_text = f"n={n} traditions | Mean admixture: {mean_admix:.2f}%"

    ax.set_title(f'{motif_label}\nDistribution vs Neanderthal Admixture', fontsize=14, fontweight='bold')
    ax.text(0.5, -0.08, stats_text, transform=ax.transAxes,
            fontsize=10, ha='center', style='italic')

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#fee090',
               markersize=10, markeredgecolor='black', label=f'Has motif (n={n})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#d4d4d4',
               markersize=6, alpha=0.5, label=f'No motif (n={len(absent)})'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")

# Generate maps for each key motif
for label, col in KEY_MOTIFS.items():
    if col not in motifs.columns:
        continue
    safe_name = col.split('(')[1].rstrip(')') if '(' in col else col
    safe_name = safe_name.replace(' ', '_').replace('/', '_')
    make_motif_map(label, col, f'map_{safe_name}.png')

# ── Summary Comparison Plot ────────────────────────────────────────────────────
print("\nGenerating summary comparison...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, (label, col) in enumerate(KEY_MOTIFS.items()):
    if i >= 8 or col not in motifs.columns:
        continue
    ax = axes[i]

    present = motifs[motifs[col] == 1]['neanderthal_pct']
    absent = motifs[motifs[col] == 0]['neanderthal_pct']

    # Box plot
    data = [absent.values, present.values]
    bp = ax.boxplot(data, labels=['Absent', 'Present'], patch_artist=True,
                    widths=0.6)
    bp['boxes'][0].set_facecolor('#d5e8d4')
    bp['boxes'][1].set_facecolor('#dae8fc')

    # Overlay individual points (jittered)
    for j, d in enumerate(data):
        jitter = np.random.normal(0, 0.04, len(d))
        ax.scatter(np.full(len(d), j+1) + jitter, d,
                  alpha=0.15, s=5, color='black', zorder=2)

    short_label = label.split('(')[0].strip()
    ax.set_title(short_label, fontsize=9, fontweight='bold')
    ax.set_ylabel('Neanderthal %')

    r_val = results_df[results_df['motif']==label]
    if len(r_val) > 0 and not np.isnan(r_val['p_value'].values[0]):
        p = r_val['p_value'].values[0]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text(0.5, 0.95, f'p={p:.4f} {sig}', transform=ax.transAxes,
                fontsize=8, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('Neanderthal Admixture % by Motif Presence/Absence', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'summary_boxplots.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {OUTPUT_DIR}/summary_boxplots.png")

# ── Regional Breakdown: "Snake turns into dragon" deep dive ────────────────────
print("\n" + "="*70)
print("DEEP DIVE: 'Snake turns into dragon' (i76a_8)")
print("="*70)

dragon_col = 'Snake turns into dragon (i76a_8)'
if dragon_col in motifs.columns:
    dragon_present = motifs[motifs[dragon_col] == 1][['group', 'lat', 'lon', 'lang_family', 'neanderthal_pct']]
    print(f"\nAll {len(dragon_present)} traditions with 'Snake turns into dragon':")
    print(dragon_present.to_string(index=False))

    print(f"\nLanguage family breakdown:")
    print(dragon_present['lang_family'].value_counts().to_string())

    print(f"\nMean latitude: {dragon_present['lat'].mean():.1f}")
    print(f"Mean longitude: {dragon_present['lon'].mean():.1f}")
    print(f"Mean admixture: {dragon_present['neanderthal_pct'].mean():.2f}%")
    print(f"Global mean admixture: {motifs['neanderthal_pct'].mean():.2f}%")

# ── Chaoskampf (Thunder vs Serpent) deep dive ──────────────────────────────────
print("\n" + "="*70)
print("DEEP DIVE: 'Thunder against serpent' (k41_10) -- Chaoskampf")
print("="*70)

chaos_col = 'Thunder against serpent (k41_10)'
if chaos_col in motifs.columns:
    chaos_present = motifs[motifs[chaos_col] == 1][['group', 'lat', 'lon', 'lang_family', 'neanderthal_pct']]
    print(f"\nAll {len(chaos_present)} traditions with Chaoskampf:")
    print(f"\nLanguage family breakdown:")
    print(chaos_present['lang_family'].value_counts().to_string())
    print(f"\nMean admixture: {chaos_present['neanderthal_pct'].mean():.2f}%")
    print(f"Global mean admixture: {motifs['neanderthal_pct'].mean():.2f}%")

# ── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("EYEBALL TEST SUMMARY")
print("="*70)
print(f"\nTotal traditions analyzed: {len(motifs)}")
print(f"Motifs tested: {len(KEY_MOTIFS)}")
print(f"\nResults ranked by strength of admixture correlation:")
print(f"{'Motif':<45} {'r':>8} {'p-value':>10} {'Sig':>5} {'n':>5}")
print("-" * 78)

ranked = results_df.dropna(subset=['point_biserial_r']).sort_values('point_biserial_r', ascending=False)
for _, row in ranked.iterrows():
    sig = '***' if row['pb_p_value'] < 0.001 else '**' if row['pb_p_value'] < 0.01 else '*' if row['pb_p_value'] < 0.05 else 'ns'
    short = row['motif'][:43]
    print(f"{short:<45} {row['point_biserial_r']:>8.4f} {row['pb_p_value']:>10.6f} {sig:>5} {int(row['n_present']):>5}")

print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print("Done.")
