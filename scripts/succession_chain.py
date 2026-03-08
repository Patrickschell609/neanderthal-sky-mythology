#!/usr/bin/env python3
"""
Succession Chain Analysis: PIE -> Sumer -> Babylon -> Canaan -> Israel
Track which motifs in each tradition belong to which layer (observation/calculation/narration)
and trace inheritance, invention, and editing through the chain.
"""

import pandas as pd
import numpy as np
from collections import defaultdict

# Load Berezkin data
df = pd.read_csv('berezkin-data/mythology-queries/data/berezkin_new.csv', sep='\t', low_memory=False)

# Load astronomical scan results (for layer classification)
astro = pd.read_csv('eyeball-results/astronomical_scan_results.csv')

# Load full measured admixture scan results (for all motifs)
full_scan = pd.read_csv('eyeball-results/iasi_measured_scan_results.csv')

# === Define the succession chain traditions ===
chain_traditions = {
    'Ancient Egypt': 118,
    'Hittite/Hurrian': 234,
    'Sumer': 237,
    'Akkad/Assyria/Babylon': 238,
    'Ugarit/Phoenicia': 236,
    'Syria (Aramaic)': 239,
    'Arabs: Palestine/Syria/Lebanon': 241,
    'Persians': 248,
    'India (literary)': 274,
    'Greek (modern)': 160,
    'Germans': 157,
}

# Also grab comparison traditions outside the Belt
outside_belt = {
    'Tlingit': None,
    'North Alaskan Inupiat': None,
    'Tonga': None,
}

# Find those rows
for idx, name in enumerate(df['groups']):
    name_str = str(name)
    if 'Tlingit' in name_str:
        outside_belt['Tlingit'] = idx
    elif 'North Alaskan Inupiat' in name_str or 'Inupiat, North Alaska' in name_str:
        outside_belt['North Alaskan Inupiat'] = idx
    elif name_str == 'Tonga':
        outside_belt['Tonga'] = idx

# Find Hebrew/Jewish/Israel - might be embedded in Palestine/Syria
# Also search for Scandinavian/Norse
for idx, name in enumerate(df['groups']):
    name_str = str(name).lower()
    if 'scandinav' in name_str or 'norse' in name_str or 'iceland' in name_str:
        print(f"  Norse candidate: Row {idx}: {df.iloc[idx]['groups']}")
    if 'jewish' in name_str or 'hebrew' in name_str or 'israel' in name_str or 'bible' in name_str:
        print(f"  Hebrew candidate: Row {idx}: {df.iloc[idx]['groups']}")

# Get motif columns (everything after metadata)
# First motif column starts at index 12 (a1_1)
motif_start = 12
motif_cols = df.columns[motif_start:]
print(f"\nTotal motif columns: {len(motif_cols)}")
print(f"First 5: {list(motif_cols[:5])}")
print(f"Last 5: {list(motif_cols[-5:])}")

# === Build Layer Classification ===
# Layer 1 (Observation): Positive astronomical motifs (deep substrate)
# Layer 3 (Narration): Negative astronomical motifs (Belt product)
# Use full scan for all motifs

# Astronomical motifs by direction
astro_positive = set(astro[astro['direction'] == 'POS']['motif'].values)
astro_negative = set(astro[astro['direction'] == 'NEG']['motif'].values)

# All motifs by direction from full scan
# Column names: motif_code, direction (POSITIVE/NEGATIVE), bonferroni_p, bh_fdr
all_positive_bonf = set(full_scan[(full_scan['direction'] == 'POSITIVE') & (full_scan['bonferroni_p'] < 0.05)]['motif_code'].values)
all_negative_bonf = set(full_scan[(full_scan['direction'] == 'NEGATIVE') & (full_scan['bonferroni_p'] < 0.05)]['motif_code'].values)
all_positive_fdr = set(full_scan[(full_scan['direction'] == 'POSITIVE') & (full_scan['bh_fdr'] < 0.05)]['motif_code'].values)
all_negative_fdr = set(full_scan[(full_scan['direction'] == 'NEGATIVE') & (full_scan['bh_fdr'] < 0.05)]['motif_code'].values)

print(f"\n=== MOTIF LAYER CLASSIFICATION ===")
print(f"Positive Bonferroni: {len(all_positive_bonf)}")
print(f"Negative Bonferroni: {len(all_negative_bonf)}")
print(f"Positive FDR: {len(all_positive_fdr)}")
print(f"Negative FDR: {len(all_negative_fdr)}")

# Key religious/proto-religious motifs to track specifically
# (From Phase 2 split analysis)
religious_motifs = {
    # Creation layer (observation/deep)
    'a32_2': 'Figure on lunar disc',
    'a32d_2': 'Man in the Moon',
    'b77a_3': 'Giant pushed sky up',
    'b77_3': 'Primeval sky close to earth',
    'i84_2': 'MW snow-shoes track',
    'k26_10': 'Hole in firmament',

    # Belt-enriched proto-religious (survived inside Belt as religion)
    'b79_3': 'Cosmic egg',
    'b80_3': 'Purusha (cosmic sacrifice)',
    'b30b_2': 'Babylonian tower',
    'b46_2': 'Ursa Major as seven men',
    'i120_2': 'Salt-grinding mill',
    'a2b_1': 'Extra suns annihilated',
    'a4_1': 'Female sun',

    # Death/eschatology
    'h36_6': 'Personified Death',
    'h32_6': 'Prohibited fruit (origin of death)',
    'h33_6': 'Search of immortality',
    'h38_6': 'Sinners in other world',
    'h1_6': 'Body + soul dualism',
    'h34a_6': 'Broken figure of first man',
    'h30_6': 'Origin of death: falsified message',

    # Flood
    'c9_3': 'Flood',

    # Astronomical narration (Belt)
    'i59_2': 'MW spilled straw',
    'b42q_2': 'Ursa Major carriage',
    'i110b_2': 'Orion mowers',
    'i95_2': 'Pleiades sieve for grain',
}

# === Extract profiles for succession chain ===
print(f"\n{'='*100}")
print(f"SUCCESSION CHAIN: MOTIF PROFILES")
print(f"{'='*100}")

results = {}

for name, row_idx in chain_traditions.items():
    row = df.iloc[row_idx]

    # Count total motifs present
    motif_values = row[motif_cols].values
    # Convert to numeric, NaN -> 0
    motif_numeric = np.nan_to_num(pd.to_numeric(pd.Series(motif_values), errors='coerce').values, nan=0.0)
    total_present = int((motif_numeric > 0).sum())

    # Count by layer
    pos_bonf_count = 0
    neg_bonf_count = 0
    pos_fdr_count = 0
    neg_fdr_count = 0

    present_motifs = set()
    for col in motif_cols:
        val = row[col]
        try:
            if float(val) > 0:
                present_motifs.add(col)
        except (ValueError, TypeError):
            pass

    pos_bonf_count = len(present_motifs & all_positive_bonf)
    neg_bonf_count = len(present_motifs & all_negative_bonf)
    pos_fdr_count = len(present_motifs & all_positive_fdr)
    neg_fdr_count = len(present_motifs & all_negative_fdr)

    # Religious motif profile
    religious_present = {}
    for motif_id, motif_name in religious_motifs.items():
        if motif_id in present_motifs:
            religious_present[motif_id] = motif_name

    results[name] = {
        'total': total_present,
        'pos_bonf': pos_bonf_count,
        'neg_bonf': neg_bonf_count,
        'pos_fdr': pos_fdr_count,
        'neg_fdr': neg_fdr_count,
        'ratio': pos_bonf_count / max(neg_bonf_count, 1),
        'present_motifs': present_motifs,
        'religious': religious_present,
    }

    print(f"\n--- {name} (row {row_idx}) ---")
    print(f"  Total motifs: {total_present}")
    print(f"  Positive Bonf: {pos_bonf_count} | Negative Bonf: {neg_bonf_count} | Ratio: {pos_bonf_count/max(neg_bonf_count,1):.3f}")
    print(f"  Positive FDR: {pos_fdr_count} | Negative FDR: {neg_fdr_count}")
    print(f"  Religious/proto-religious motifs present ({len(religious_present)}):")
    for mid, mname in sorted(religious_present.items()):
        layer = 'DEEP/OBSERVATION' if mid in all_positive_bonf or mid in all_positive_fdr else 'BELT/NARRATION' if mid in all_negative_bonf or mid in all_negative_fdr else 'NEUTRAL'
        print(f"    [{layer}] {mname} ({mid})")

# === Succession Chain Comparison ===
print(f"\n{'='*100}")
print(f"SUCCESSION CHAIN: PAIRWISE INHERITANCE")
print(f"{'='*100}")

chain_order = [
    ('Sumer', 'Akkad/Assyria/Babylon'),
    ('Akkad/Assyria/Babylon', 'Ugarit/Phoenicia'),
    ('Ugarit/Phoenicia', 'Syria (Aramaic)'),
    ('Ugarit/Phoenicia', 'Arabs: Palestine/Syria/Lebanon'),
    ('Sumer', 'Persians'),
    ('Sumer', 'India (literary)'),
    ('Ancient Egypt', 'Greek (modern)'),
    ('Hittite/Hurrian', 'Greek (modern)'),
    ('Persians', 'India (literary)'),
]

for source, target in chain_order:
    s_motifs = results[source]['present_motifs']
    t_motifs = results[target]['present_motifs']

    shared = s_motifs & t_motifs
    source_only = s_motifs - t_motifs
    target_only = t_motifs - s_motifs

    # Jaccard similarity
    union = s_motifs | t_motifs
    jaccard = len(shared) / len(union) if union else 0

    # What layer are the shared motifs?
    shared_pos = len(shared & all_positive_bonf)
    shared_neg = len(shared & all_negative_bonf)

    # What layer are the target-only motifs (innovations)?
    innov_pos = len(target_only & all_positive_bonf)
    innov_neg = len(target_only & all_negative_bonf)

    print(f"\n{source} -> {target}")
    print(f"  Shared: {len(shared)} | {source}-only: {len(source_only)} | {target}-only (innovations): {len(target_only)}")
    print(f"  Jaccard: {jaccard:.3f}")
    print(f"  Shared layer: {shared_pos} positive Bonf, {shared_neg} negative Bonf")
    print(f"  Innovation layer: {innov_pos} positive Bonf, {innov_neg} negative Bonf")

# === Religious Motif Tracking Through Chain ===
print(f"\n{'='*100}")
print(f"RELIGIOUS MOTIF TRACKING: Which motifs appear where in the chain?")
print(f"{'='*100}")

# Core succession: Sumer -> Akkad/Babylon -> Ugarit -> Palestine
core_chain = ['Sumer', 'Akkad/Assyria/Babylon', 'Ugarit/Phoenicia', 'Syria (Aramaic)', 'Arabs: Palestine/Syria/Lebanon']
# Branches
branches = {
    'Egypt branch': ['Ancient Egypt', 'Greek (modern)'],
    'Persian branch': ['Persians', 'India (literary)'],
    'Anatolian branch': ['Hittite/Hurrian', 'Greek (modern)'],
}

print(f"\nCore Chain: {' -> '.join(core_chain)}")
print(f"{'Motif':<45} | ", end='')
for name in core_chain:
    short = name[:12]
    print(f"{short:>12} | ", end='')
print()
print('-' * (45 + 2 + len(core_chain) * 15))

for motif_id, motif_name in sorted(religious_motifs.items(), key=lambda x: x[1]):
    print(f"{motif_name:<45} | ", end='')
    for name in core_chain:
        has = 'YES' if motif_id in results[name].get('religious', {}) else '---'
        print(f"{has:>12} | ", end='')
    print()

# Branches
for branch_name, branch_chain in branches.items():
    print(f"\n{branch_name}: {' -> '.join(branch_chain)}")
    print(f"{'Motif':<45} | ", end='')
    for name in branch_chain:
        short = name[:12]
        print(f"{short:>12} | ", end='')
    print()
    print('-' * (45 + 2 + len(branch_chain) * 15))

    for motif_id, motif_name in sorted(religious_motifs.items(), key=lambda x: x[1]):
        present_anywhere = any(motif_id in results[name].get('religious', {}) for name in branch_chain)
        if present_anywhere:
            print(f"{motif_name:<45} | ", end='')
            for name in branch_chain:
                has = 'YES' if motif_id in results[name].get('religious', {}) else '---'
                print(f"{has:>12} | ", end='')
            print()

# === Layer ratios across the chain ===
print(f"\n{'='*100}")
print(f"LAYER RATIOS ACROSS ALL TRADITIONS")
print(f"{'='*100}")
print(f"{'Tradition':<35} {'Total':>6} {'Pos_B':>6} {'Neg_B':>6} {'Ratio':>8} {'Layer':<15}")
print('-' * 85)

all_traditions = list(chain_traditions.keys())
# Sort by ratio
all_traditions.sort(key=lambda x: results[x]['ratio'], reverse=True)

for name in all_traditions:
    r = results[name]
    layer = 'OBSERVATION' if r['ratio'] > 0.15 else 'MIXED' if r['ratio'] > 0.05 else 'NARRATION'
    print(f"{name:<35} {r['total']:>6} {r['pos_bonf']:>6} {r['neg_bonf']:>6} {r['ratio']:>8.3f} {layer:<15}")

# === What did each tradition LOSE from Sumer? ===
print(f"\n{'='*100}")
print(f"WHAT EACH TRADITION LOST/GAINED FROM SUMER")
print(f"{'='*100}")

sumer_motifs = results['Sumer']['present_motifs']
sumer_religious = results['Sumer']['religious']

for name in ['Akkad/Assyria/Babylon', 'Ugarit/Phoenicia', 'Persians', 'India (literary)', 'Greek (modern)']:
    t_religious = results[name]['religious']

    # Religious motifs lost (in Sumer but not in target)
    lost = {k: v for k, v in sumer_religious.items() if k not in t_religious}
    # Religious motifs gained (in target but not in Sumer)
    gained = {k: v for k, v in t_religious.items() if k not in sumer_religious}
    # Religious motifs inherited (in both)
    inherited = {k: v for k, v in sumer_religious.items() if k in t_religious}

    print(f"\n{name}:")
    print(f"  Inherited from Sumer ({len(inherited)}): {', '.join(v for v in inherited.values())}")
    print(f"  Lost from Sumer ({len(lost)}): {', '.join(v for v in lost.values())}")
    print(f"  Gained / Invented ({len(gained)}): {', '.join(v for v in gained.values())}")

# === Unique Belt innovations by tradition ===
print(f"\n{'='*100}")
print(f"BELT-LAYER INNOVATIONS: What negative-Bonf motifs appear ONLY in one tradition?")
print(f"{'='*100}")

for name in ['Sumer', 'Akkad/Assyria/Babylon', 'Ancient Egypt', 'Persians', 'Greek (modern)', 'India (literary)']:
    unique_neg = results[name]['present_motifs'] & all_negative_bonf
    # Check if any are unique to this tradition (not in any other chain tradition)
    for motif in sorted(unique_neg):
        found_elsewhere = False
        for other_name in chain_traditions:
            if other_name != name and motif in results[other_name]['present_motifs']:
                found_elsewhere = True
                break
        if not found_elsewhere:
            # Get motif name from full scan
            motif_info = full_scan[full_scan['motif_code'] == motif]
            if len(motif_info) > 0:
                mname = motif
                # Full scan doesn't have names, just codes
                print(f"  {name}: {mname} ({motif})")
