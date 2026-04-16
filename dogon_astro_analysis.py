#!/usr/bin/env python3
"""
Dogon Astronomical Motif Profile Analysis
==========================================
Searches Berezkin mythology database for Dogon and West African traditions,
extracts astronomical motif values, classifies them by layer, and compares
profiles across regions.
"""

import csv
import sys
from collections import defaultdict

# ============================================================
# 1. LOAD DATA
# ============================================================

BEREZKIN_PATH = "/home/oday/Desktop/neanderthal-myth-paper/berezkin-data/mythology-queries/data/berezkin_new.csv"
ASTRO_SCAN_PATH = "/home/oday/Desktop/neanderthal-myth-paper/eyeball-results/astronomical_scan_results.csv"

# Load Berezkin data
print("=" * 80)
print("LOADING BEREZKIN DATABASE")
print("=" * 80)

with open(BEREZKIN_PATH, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)
    rows = list(reader)

print(f"Header has {len(header)} columns")
print(f"Data has {len(rows)} rows")
print(f"First column name: '{header[0]}'")
print(f"Column names (first 12): {header[:12]}")

# Build column index
col_idx = {name: i for i, name in enumerate(header)}

# ============================================================
# 2. SEARCH FOR DOGON AND WEST AFRICAN TRADITIONS
# ============================================================

print("\n" + "=" * 80)
print("SEARCHING FOR DOGON & WEST AFRICAN TRADITIONS")
print("=" * 80)

search_terms = ['dogon', 'mali', 'bambara', 'mande', 'soninke', 'bozo',
                'mossi', 'fulani', 'fula', 'peul', 'hausa', 'wolof',
                'serer', 'mandinka', 'akan', 'ewe', 'fon', 'yoruba',
                'igbo', 'nupe', 'tiv', 'songhai', 'songhay', 'tuareg',
                'manding', 'malinke', 'kasena', 'lobi', 'bwa', 'bobo',
                'senufo', 'minianka', 'kurumba', 'gurunsi', 'dagara',
                'birifor', 'tallens', 'tallensi', 'dagomba', 'mamprusi',
                'konkomba']

# Also search European traditions for comparison
european_terms = ['greek', 'roman', 'german', 'norse', 'celtic', 'irish',
                  'welsh', 'scottish', 'french', 'spanish', 'italian',
                  'slavic', 'russian', 'ukrainian', 'polish', 'czech',
                  'finnish', 'estonian', 'latvian', 'lithuanian',
                  'hungarian', 'romanian', 'albanian', 'basque',
                  'scandinavian', 'danish', 'swedish', 'norwegian',
                  'icelandic', 'balkan', 'portuguese', 'dutch',
                  'british', 'english', 'scots', 'breton', 'provenc',
                  'occitan', 'catalan', 'galician', 'bulgarian', 'serbian',
                  'croatian', 'bosnian', 'greek_ancient', 'macedon']

# Search - check tradition name (col 1 = 'groups') and also language family columns
groups_col = col_idx.get('groups', 1)

found_wafrica = {}
found_europe = {}

for row_i, row in enumerate(rows):
    if len(row) < 12:
        continue
    trad_name = row[groups_col].strip() if groups_col < len(row) else ""
    trad_lower = trad_name.lower()

    # Also check language family columns
    lang_info = ""
    for lcol in ['lang1', 'lang2', 'lang3', 'areas1', 'AREA2', 'areas3']:
        if lcol in col_idx and col_idx[lcol] < len(row):
            lang_info += " " + row[col_idx[lcol]].lower()

    # Check West African
    for term in search_terms:
        if term in trad_lower or term in lang_info:
            found_wafrica[trad_name] = row_i
            break

    # Check European
    for term in european_terms:
        if term in trad_lower:
            found_europe[trad_name] = row_i
            break

print(f"\nWest African traditions found ({len(found_wafrica)}):")
for name, idx in sorted(found_wafrica.items()):
    row = rows[idx]
    lat = row[col_idx.get('latit', 2)] if 'latit' in col_idx else "?"
    lon = row[col_idx.get('longit', 3)] if 'longit' in col_idx else "?"
    lang = row[col_idx.get('lang1', 9)] if 'lang1' in col_idx else "?"
    area = row[col_idx.get('AREA2', 7)] if 'AREA2' in col_idx else "?"
    print(f"  Row {idx+2}: {name:25s} lat={lat:>7s} lon={lon:>7s} lang={lang:20s} area={area}")

print(f"\nEuropean traditions found ({len(found_europe)}):")
for name, idx in sorted(found_europe.items()):
    row = rows[idx]
    lat = row[col_idx.get('latit', 2)] if 'latit' in col_idx else "?"
    lon = row[col_idx.get('longit', 3)] if 'longit' in col_idx else "?"
    print(f"  Row {idx+2}: {name:25s} lat={lat:>7s} lon={lon:>7s}")

# ============================================================
# 3. LOAD ASTRONOMICAL SCAN RESULTS - GET MOTIF LIST
# ============================================================

print("\n" + "=" * 80)
print("LOADING ASTRONOMICAL SCAN RESULTS")
print("=" * 80)

astro_motifs = []
with open(ASTRO_SCAN_PATH, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if not row.get('motif'):
            continue
        astro_motifs.append({
            'motif': row['motif'],
            'name': row['name'],
            'direction': row['direction'],
            'coef': float(row['coef']) if row.get('coef') else 0,
            'p': float(row['p']) if row.get('p') else 1,
            'type': row.get('type', 'OTHER'),
            'OR': float(row['OR']) if row.get('OR') else 1,
        })

print(f"Total astronomical motifs in scan: {len(astro_motifs)}")

# Classify into observation vs narration layer
# OBSERVATION LAYER (POS direction = deep substrate):
#   lunar disc figure (a32_2), Man in Moon (a32d_2), Giant pushed sky (b77a_3),
#   hole in firmament (k26_10), MW snow-shoes track (i84_2), sky opening covered (k26a_10),
#   rising/falling sky (i22a_3), stars are people (i72_2), primeval sky close (b77_3),
#   cosmic hunt (b42_2), sky hunters pursue ungulate (b42b_2), cosmic egg (b79_3)
# NARRATION LAYER (NEG direction = Belt product):
#   Ursa Major carriage (b42q_2), Ursa Major/Minor twins (i121_2),
#   Orion mowers (i110b_2), Pleiades sieve (i95_2), MW spilled straw (i59_2),
#   Ursa Major bear (b42p_2), star plough (i110a_2), Pleiades hen (i98a_2),
#   Polaris pole/nail (i85_2), Pleiades openings (i94_2)

observation_motifs = set()
narration_motifs = set()

for m in astro_motifs:
    if m['direction'] == 'POS':
        observation_motifs.add(m['motif'])
    elif m['direction'] == 'NEG':
        narration_motifs.add(m['motif'])

print(f"Observation-layer motifs (POS direction): {len(observation_motifs)}")
print(f"Narration-layer motifs (NEG direction): {len(narration_motifs)}")

# ============================================================
# 4. EXTRACT DOGON ASTRONOMICAL PROFILE
# ============================================================

print("\n" + "=" * 80)
print("DOGON ASTRONOMICAL MOTIF PROFILE")
print("=" * 80)

# Find specifically Dogon
dogon_rows = {name: idx for name, idx in found_wafrica.items()
              if 'dogon' in name.lower()}

if not dogon_rows:
    print("WARNING: No row with 'Dogon' in name found!")
    print("Searching all tradition names for partial matches...")
    for row_i, row in enumerate(rows):
        trad_name = row[groups_col].strip() if groups_col < len(row) else ""
        if 'dogon' in trad_name.lower() or 'dog' in trad_name.lower():
            print(f"  Possible match: '{trad_name}' at row {row_i+2}")
            dogon_rows[trad_name] = row_i

# For each Dogon tradition, extract astronomical motif values
def extract_astro_profile(row_idx, tradition_name):
    row = rows[row_idx]
    profile = {}
    for m in astro_motifs:
        motif_code = m['motif']
        # Try case-insensitive column lookup
        col_i = None
        for h_name, h_idx in col_idx.items():
            if h_name.lower() == motif_code.lower():
                col_i = h_idx
                break
        if col_i is not None and col_i < len(row):
            try:
                val = int(row[col_i])
            except (ValueError, TypeError):
                val = 0
            profile[motif_code] = val
        else:
            profile[motif_code] = None  # column not found
    return profile

# Extract profiles for all groups
all_profiles = {}

# Dogon
for name, idx in dogon_rows.items():
    profile = extract_astro_profile(idx, name)
    all_profiles[name] = profile

# West African neighbors
for name, idx in found_wafrica.items():
    if name not in dogon_rows:
        profile = extract_astro_profile(idx, name)
        all_profiles[name] = profile

# European
for name, idx in found_europe.items():
    profile = extract_astro_profile(idx, name)
    all_profiles[name] = profile

# Print Dogon profile
for dname in sorted(dogon_rows.keys()):
    prof = all_profiles[dname]
    present = {k: v for k, v in prof.items() if v == 1}
    absent = {k: v for k, v in prof.items() if v == 0}
    missing = {k: v for k, v in prof.items() if v is None}

    print(f"\n--- {dname} ---")
    print(f"Astronomical motifs PRESENT (=1): {len(present)}")
    print(f"Astronomical motifs ABSENT (=0):  {len(absent)}")
    print(f"Astronomical motifs NOT IN DATA:  {len(missing)}")

    if present:
        print(f"\nPRESENT motifs detail:")
        obs_count = 0
        nar_count = 0
        for motif_code in sorted(present.keys()):
            # Find motif info
            motif_info = next((m for m in astro_motifs if m['motif'] == motif_code), None)
            if motif_info:
                layer = "OBSERVATION" if motif_code in observation_motifs else "NARRATION" if motif_code in narration_motifs else "UNKNOWN"
                if motif_code in observation_motifs:
                    obs_count += 1
                elif motif_code in narration_motifs:
                    nar_count += 1
                print(f"  {motif_code:20s} | {motif_info['name']:50s} | dir={motif_info['direction']:3s} | p={motif_info['p']:.6f} | layer={layer} | type={motif_info['type']}")

        print(f"\n  LAYER COUNTS:")
        print(f"    Observation layer (POS / deep substrate): {obs_count}")
        print(f"    Narration layer (NEG / Belt product):     {nar_count}")
        print(f"    Ratio observation:narration = {obs_count}:{nar_count}")

# ============================================================
# 5. COMPARE PROFILES ACROSS REGIONS
# ============================================================

print("\n" + "=" * 80)
print("REGIONAL COMPARISON: ASTRONOMICAL MOTIF COUNTS")
print("=" * 80)

def count_layers(profile):
    obs = sum(1 for k, v in profile.items() if v == 1 and k in observation_motifs)
    nar = sum(1 for k, v in profile.items() if v == 1 and k in narration_motifs)
    total = sum(1 for k, v in profile.items() if v == 1)
    return obs, nar, total

# Print all West African
print("\n--- WEST AFRICAN TRADITIONS ---")
print(f"{'Tradition':30s} | {'Total':>5s} | {'Obs':>3s} | {'Nar':>3s} | {'Obs%':>5s} | Present motifs")
print("-" * 120)

wa_obs_total = 0
wa_nar_total = 0
wa_count = 0

for name in sorted(found_wafrica.keys()):
    prof = all_profiles.get(name, {})
    obs, nar, total = count_layers(prof)
    pct = f"{obs/(obs+nar)*100:.0f}" if (obs+nar) > 0 else "N/A"
    present_motifs = [k for k, v in prof.items() if v == 1]
    present_names = []
    for pm in present_motifs:
        mi = next((m for m in astro_motifs if m['motif'] == pm), None)
        if mi:
            present_names.append(f"{pm}({mi['direction']})")
    print(f"{name:30s} | {total:5d} | {obs:3d} | {nar:3d} | {pct:>5s} | {', '.join(present_names[:8])}")
    wa_obs_total += obs
    wa_nar_total += nar
    wa_count += 1

if wa_count > 0:
    print(f"\nW. Africa average: obs={wa_obs_total/wa_count:.1f}, nar={wa_nar_total/wa_count:.1f}")

# Print European traditions
print("\n--- EUROPEAN TRADITIONS ---")
print(f"{'Tradition':30s} | {'Total':>5s} | {'Obs':>3s} | {'Nar':>3s} | {'Obs%':>5s} | Present motifs")
print("-" * 120)

eu_obs_total = 0
eu_nar_total = 0
eu_count = 0

for name in sorted(found_europe.keys()):
    prof = all_profiles.get(name, {})
    obs, nar, total = count_layers(prof)
    pct = f"{obs/(obs+nar)*100:.0f}" if (obs+nar) > 0 else "N/A"
    present_motifs = [k for k, v in prof.items() if v == 1]
    present_names = []
    for pm in present_motifs:
        mi = next((m for m in astro_motifs if m['motif'] == pm), None)
        if mi:
            present_names.append(f"{pm}({mi['direction']})")
    print(f"{name:30s} | {total:5d} | {obs:3d} | {nar:3d} | {pct:>5s} | {', '.join(present_names[:8])}")
    eu_obs_total += obs
    eu_nar_total += nar
    eu_count += 1

if eu_count > 0:
    print(f"\nEurope average: obs={eu_obs_total/eu_count:.1f}, nar={eu_nar_total/eu_count:.1f}")

# ============================================================
# 6. JACCARD SIMILARITY: DOGON vs NEIGHBORS vs EUROPE
# ============================================================

print("\n" + "=" * 80)
print("JACCARD SIMILARITY ANALYSIS")
print("=" * 80)

def jaccard(prof_a, prof_b, motif_set=None):
    """Jaccard similarity between two binary profiles over given motifs."""
    if motif_set is None:
        motif_set = set(prof_a.keys()) & set(prof_b.keys())
    a_set = {k for k in motif_set if prof_a.get(k, 0) == 1}
    b_set = {k for k in motif_set if prof_b.get(k, 0) == 1}
    if len(a_set | b_set) == 0:
        return 0.0
    return len(a_set & b_set) / len(a_set | b_set)

all_astro_codes = set(m['motif'] for m in astro_motifs)

for dname in sorted(dogon_rows.keys()):
    dogon_prof = all_profiles[dname]

    print(f"\nSimilarity of {dname} to:")

    # vs West African neighbors
    print("\n  West African neighbors:")
    wa_sims = []
    for name in sorted(found_wafrica.keys()):
        if name == dname:
            continue
        sim = jaccard(dogon_prof, all_profiles[name], all_astro_codes)
        wa_sims.append(sim)
        if sim > 0:
            print(f"    {name:30s}: Jaccard = {sim:.4f}")
    if wa_sims:
        print(f"    MEAN W.Africa Jaccard: {sum(wa_sims)/len(wa_sims):.4f}")

    # vs European traditions
    print("\n  European traditions:")
    eu_sims = []
    for name in sorted(found_europe.keys()):
        sim = jaccard(dogon_prof, all_profiles[name], all_astro_codes)
        eu_sims.append(sim)
        if sim > 0:
            print(f"    {name:30s}: Jaccard = {sim:.4f}")
    if eu_sims:
        print(f"    MEAN Europe Jaccard: {sum(eu_sims)/len(eu_sims):.4f}")

# ============================================================
# 7. DETAILED MOTIF-BY-MOTIF COMPARISON FOR KEY NARRATION MOTIFS
# ============================================================

print("\n" + "=" * 80)
print("KEY NARRATION-LAYER MOTIFS: DOGON vs REGION PREVALENCE")
print("=" * 80)

key_narration = ['i59_2', 'b42q_2', 'i121_2', 'i110b_2', 'i95_2', 'b42p_2',
                 'i110a_2', 'i98a_2', 'i85_2', 'i94_2', 'i95c_2', 'i95a_2',
                 'i128_2', 'b42n_2', 'b46_2', 'b46a_2', 'i126_2', 'b42t_2',
                 'b42l_2', 'i85a_2', 'i85b_2']

key_observation = ['a32_2', 'a32d_2', 'b77a_3', 'k26_10', 'i84_2', 'i72_2',
                   'b42_2', 'i22a_3', 'b77_3', 'k26a_10', 'e5c_5', 'a36_4',
                   'i66_2', 'b42b_2', 'a38_1', 'a24_1', 'c19_3', 'a22_1',
                   'd12_6', 'j57_10', 'a44_2']

print(f"\n{'Motif':15s} | {'Description':45s} | {'Dir':>3s} | ", end="")
for dname in sorted(dogon_rows.keys()):
    print(f"{dname[:8]:>8s} | ", end="")
print(f"{'WA avg':>6s} | {'EU avg':>6s}")
print("-" * 140)

for motif_code in key_narration + key_observation:
    mi = next((m for m in astro_motifs if m['motif'] == motif_code), None)
    if not mi:
        continue

    desc = mi['name'][:45]
    direction = mi['direction']

    # Dogon values
    dogon_vals = []
    for dname in sorted(dogon_rows.keys()):
        val = all_profiles[dname].get(motif_code, None)
        dogon_vals.append(val)

    # W. Africa average
    wa_vals = [all_profiles[n].get(motif_code, 0) for n in found_wafrica.keys()
               if n not in dogon_rows and all_profiles[n].get(motif_code) is not None]
    wa_avg = sum(v for v in wa_vals if v is not None) / len(wa_vals) if wa_vals else 0

    # Europe average
    eu_vals = [all_profiles[n].get(motif_code, 0) for n in found_europe.keys()
               if all_profiles[n].get(motif_code) is not None]
    eu_avg = sum(v for v in eu_vals if v is not None) / len(eu_vals) if eu_vals else 0

    print(f"{motif_code:15s} | {desc:45s} | {direction:>3s} | ", end="")
    for val in dogon_vals:
        v_str = str(val) if val is not None else "?"
        print(f"{v_str:>8s} | ", end="")
    print(f"{wa_avg:6.3f} | {eu_avg:6.3f}")

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

for dname in sorted(dogon_rows.keys()):
    prof = all_profiles[dname]
    obs, nar, total = count_layers(prof)

    present_obs = [k for k, v in prof.items() if v == 1 and k in observation_motifs]
    present_nar = [k for k, v in prof.items() if v == 1 and k in narration_motifs]

    print(f"\n{dname}:")
    print(f"  Total astronomical motifs present: {total}")
    print(f"  Observation-layer (POS/deep substrate): {obs}")
    for m in present_obs:
        mi = next((x for x in astro_motifs if x['motif'] == m), None)
        if mi:
            print(f"    - {m}: {mi['name']}")
    print(f"  Narration-layer (NEG/Belt product): {nar}")
    for m in present_nar:
        mi = next((x for x in astro_motifs if x['motif'] == m), None)
        if mi:
            print(f"    - {m}: {mi['name']}")

    if obs + nar > 0:
        print(f"\n  OBSERVATION:NARRATION ratio = {obs}:{nar} ({obs/(obs+nar)*100:.0f}% observation)")

    # Regional comparison
    wa_sims_local = []
    for name in found_wafrica.keys():
        if name != dname:
            sim = jaccard(prof, all_profiles[name], all_astro_codes)
            wa_sims_local.append(sim)

    eu_sims_local = []
    for name in found_europe.keys():
        sim = jaccard(prof, all_profiles[name], all_astro_codes)
        eu_sims_local.append(sim)

    wa_mean = sum(wa_sims_local)/len(wa_sims_local) if wa_sims_local else 0
    eu_mean = sum(eu_sims_local)/len(eu_sims_local) if eu_sims_local else 0

    print(f"\n  Mean Jaccard similarity to W. African neighbors: {wa_mean:.4f}")
    print(f"  Mean Jaccard similarity to European traditions:  {eu_mean:.4f}")

    if wa_mean > eu_mean:
        print(f"  --> Dogon astronomical profile is MORE SIMILAR to West African neighbors")
    elif eu_mean > wa_mean:
        print(f"  --> Dogon astronomical profile is MORE SIMILAR to European traditions")
    else:
        print(f"  --> Equal similarity to both regions")

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)
print("""
If Dogon astronomical motifs are predominantly OBSERVATION-layer (POS direction):
  -> They share the deep, possibly Paleolithic substrate of sky-watching
  -> This is consistent with INDIGENOUS astronomical tradition

If Dogon astronomical motifs are predominantly NARRATION-layer (NEG direction):
  -> They share the elaborated constellation-story layer typical of the
     Neolithic / Bronze Age Mediterranean-to-Central-Asian Belt
  -> This would suggest IMPORTED astronomical knowledge (via trans-Saharan contact)

If Dogon's Jaccard similarity to West African neighbors > Europe:
  -> Their astronomical motifs are regionally typical, not anomalous imports

If Dogon's Jaccard similarity to Europe > West African neighbors:
  -> Their astronomical motifs resemble European/Belt patterns more than
     their geographic neighbors, supporting diffusion hypothesis
""")
