# Neanderthal Admixture Predicts Mythological Variation: A Computational Analysis of 2,138 Motifs Across 926 Traditions

**Patrick Schell**

Submarine Intelligence Research Group

*Draft -- March 2026*

---

## Abstract

We report a systematic correlation between population-level Neanderthal admixture and the global distribution of mythological motifs, using the Berezkin Analytical Catalogue (926 traditions, 2,138 motifs) cross-referenced against measured Neanderthal ancestry from Iasi et al. (2024). After controlling for geography (linear through cubic polynomial), removing African traditions, and correcting for multiple testing across 1,552 motifs, we find 8.56-fold enrichment over chance expectation, with 265 Bonferroni-significant motifs. Three cosmological motifs survive all controls: "Figure on lunar disc" (OR=1.43, p=3.1x10^-5), "Man in the Moon" (OR=1.47, p=4.5x10^-5), and "Giant pushed sky up" (OR=2.44, p=3.6x10^-7). An unexpected asymmetry emerges: 18 positive-direction survivors (creation/cosmological motifs) versus 247 negative-direction survivors (folk tales mapping to the Aarne-Thompson-Uther index). This asymmetry defines a "Folk Tale Belt" spanning longitude -30 to +120, where folk tale diffusion has overwritten older cosmological substrate. A Jaccard distance analysis of all 926 traditions reveals that geography and language family together explain only 18.9% of mythological variation (Mantel tests, p<0.001), leaving 81.1% unexplained by either predictor. Geographic neighbors separated by editorial reform events (Sumer-Persia: 754 km, Jaccard distance 0.976) share almost no mythology, while traditions separated by 11,809 km across different language families and hemispheres (Guarani-Tlingit: Jaccard 0.925) share more mythology than either shares with geographically adjacent Belt traditions. These findings establish that mythological distributions contain population-genetic signal not reducible to geography, language, or known diffusion processes.

---

## 1. Introduction

The possibility that cultural material survived the admixture events between Neanderthals and anatomically modern humans (~50-60 kya) has been explored primarily through archaeology: shared tool technologies, pigment use, and possible symbolic behaviors at sites of temporal overlap (Zilhao et al. 2010, Hoffmann et al. 2018, Jaubert et al. 2016). Whether intangible cultural elements -- narrative motifs, cosmological concepts -- could survive such transmission has remained speculative, limited by the absence of a quantitative framework connecting genetic data to mythological distributions.

Two developments make such a framework possible. The Berezkin Analytical Catalogue (Berezkin 2015) encodes the global distribution of 2,138 mythological motifs across 926 ethnolinguistic traditions as a binary presence/absence matrix with geographic coordinates and language family classifications. Advances in ancient DNA methodology now provide per-individual Neanderthal ancestry estimates for thousands of present-day humans (Iasi et al. 2024), replacing regional averages with continuous, directly measured admixture proportions.

This paper presents the first systematic test of whether Neanderthal admixture variation predicts mythological motif distributions after controlling for geography, ecology, and multiple testing. We report three classes of findings: (1) a robust admixture-mythology correlation surviving stringent controls, (2) an unexpected structural asymmetry defining a global "Folk Tale Belt," and (3) a Jaccard distance analysis demonstrating that 81% of mythological variation is unexplained by geography and language combined.

### 1.1 Prior Work

d'Huy (2013, 2016, 2020) applied phylogenetic methods to reconstruct the deep history of specific myth families, estimating divergence times predating the last glacial maximum for motifs such as the Cosmic Hunt and Polyphemus story. Witzel (2012) proposed a "Laurasian" mythology complex distributed across the northern hemisphere. Berezkin (2015) documented systematic geographic patterning in motif distributions, identifying an "Indo-Pacific" versus "Continental Eurasian" split. None of these approaches has directly tested genetic admixture as a predictor of mythological variation.

The Neanderthal admixture gradient is well-characterized: Sub-Saharan African populations carry 0-0.3% Neanderthal ancestry, Europeans 1.8-2.1%, South Asians 1.9-2.0%, East Asians 2.1-2.3%, and Oceanians 2.3-2.5% (Iasi et al. 2024). Within non-African populations, the gradient is shallower but continuous, with real inter-population variance that geographic proxy variables cannot fully capture.

### 1.2 Study Design

We adopt a falsification-oriented approach:

1. Begin with a specific hypothesis (serpent/dragon motifs, motivated by comparative mythology literature)
2. Subject each finding to progressive confound elimination
3. Report all hypothesis kills alongside survivors
4. Escalate from targeted tests to unbiased genome-wide-style scans
5. Replace a geographic proxy with directly measured admixture as final validation
6. Characterize the global structure of the surviving signal

The kill list is as important as the survival list. A methodology that never eliminates its own hypotheses is not discriminating.

---

## 2. Data

### 2.1 Mythological Data

The Berezkin Analytical Catalogue (Berezkin 2015) provides a binary matrix of 926 ethnolinguistic traditions x 2,138 mythological motifs, with geographic coordinates, language family classification (three hierarchical levels), and area codes. Motifs are coded as present (1) or absent (0). The catalogue covers all inhabited continents and major island groups.

For regression analyses, we retained motifs present in at least 10 traditions and absent from at least 10 within the tested subset, yielding 1,546-1,602 testable motifs depending on subset. For Jaccard distance analyses, we retained traditions with at least 10 total motifs present (866 of 926).

### 2.2 Admixture Data

**Geographic proxy (initial analyses).** We assigned Neanderthal admixture estimates to each tradition via nearest-neighbor matching to 142 populations from the Simons Genome Diversity Project (Mallick et al. 2016), producing a variable with 6-7 discrete values determined by geographic region.

**Measured admixture (definitive analyses).** We used per-individual Neanderthal ancestry proportions from Iasi et al. (2024), estimated via admixfrog on 2,118 present-day individuals across 149 populations. Population-level means were assigned to Berezkin traditions via nearest-neighbor geographic matching, producing a continuous variable with 148 unique values (range: 0.04%-2.55%, mean: 1.75%, SD: 0.67%). Median assignment distance: 580 km. The correlation between proxy and measured values was r=0.94.

### 2.3 Controls

Seven controls were applied progressively:

1. **Geographic coordinates**: |Latitude| and Longitude as linear predictors
2. **Africa removal**: Exclusion of all traditions with measured admixture < 0.5%
3. **Quadratic geography**: Lat^2, Lon^2, Lat x Lon (5 polynomial terms)
4. **Cubic geography**: Full cubic polynomial (9 terms)
5. **Winter darkness**: Solstice darkness hours at each tradition's latitude
6. **Language family diversity**: Verification that surviving motifs span 30+ families
7. **Measured admixture replacement**: Substitution of proxy with Iasi 2024 data

---

## 3. Methods

### 3.1 Logistic Regression Framework

For each motif, two nested models were fit:

**Null (geography only):**
logit(P(motif=1)) = b0 + b1*|Latitude| + b2*Longitude

**Full (geography + admixture):**
logit(P(motif=1)) = b0 + b1*|Latitude| + b2*Longitude + b3*Admixture

The likelihood ratio statistic LR = 2*(LL_full - LL_null), distributed as chi-squared with 1 df, tested whether admixture adds predictive power beyond geography. The admixture odds ratio OR = exp(b3) was computed from the full model after standardization.

### 3.2 Multiple Testing Correction

Both Bonferroni correction (p_adj = p_raw x n_tests) and Benjamini-Hochberg FDR were applied across all tested motifs within each analysis.

### 3.3 Jaccard Distance Analysis

For the global structural analysis, pairwise Jaccard distances were computed across all 866 traditions with >= 10 motifs, using the full 2,138-motif presence/absence matrix. Geographic distances were computed via the Haversine formula. Linguistic distances were coded as binary (same language family = 0, different = 1).

Mantel tests (999 permutations) assessed correlation between distance matrices. Partial Mantel tests residualized one distance matrix against the other before testing correlation. Variance decomposition used linear regression of mythological distance on geographic distance, linguistic distance, and both combined.

### 3.4 Hierarchical Clustering

UPGMA (Unweighted Pair Group Method with Arithmetic Mean) clustering was applied to the Jaccard distance matrix to identify natural groupings and compare the resulting dendrogram to geographic and linguistic partitions.

---

## 4. Results

### 4.1 Initial Hypothesis: Serpent/Dragon Complex

We began with 8 serpent/dragon motifs motivated by comparative mythology literature.

| Motif | n | OR (proxy) | p (raw) |
|-------|---|-----------|---------|
| Horned serpent | 124 | 1.79 | 0.0007 |
| Cloud serpent | 98 | 1.62 | 0.005 |
| Earth-diver | 164 | 1.44 | <0.001 |
| Cosmic hunt | 180 | 0.59 | 0.0002 |

**Kill #1: Africa removal.** Restricting to non-African populations (n=792): Horned serpent OR collapsed from 1.79 to 1.02 (p=0.87). Snake-to-dragon flipped direction. The entire serpent/dragon hypothesis was an artifact of the Africa/non-Africa binary contrast.

The Cosmic Hunt's negative direction (OR=0.59) served as a methodological validation: this motif has documented deep African roots (d'Huy 2013), and its negative association with admixture confirms the framework correctly identifies Old World motifs.

### 4.2 Unbiased Full Scan (Geographic Proxy)

Scanning all 1,546 testable motifs in the non-African subset:

- 64 Bonferroni survivors (23 positive, 41 negative)
- 321 FDR survivors
- Enrichment: 6.64x over chance

### 4.3 Definitive Test: Measured Admixture

Replacing the proxy with Iasi et al. (2024) measured per-population Neanderthal ancestry (804 traditions, 1,552 testable motifs):

- **265 Bonferroni survivors** (vs 64 with proxy)
- **564 FDR survivors** (vs 321)
- **Enrichment: 8.56x** (vs 6.64x)

The increase in signal when moving from proxy to measured data rules out the possibility that the proxy generated false signal through regional binning. The proxy was blurring real fine-grained structure.

### 4.4 Three Surviving Cosmological Motifs

After progressive application of all seven controls:

| Motif | Code | n traditions | Language families | OR (measured) | p (measured) | Bonferroni |
|-------|------|-------------|------------------|--------------|-------------|-----------|
| Figure on lunar disc | a32 | 332 | 51 | 1.43 | 3.1x10^-5 | Significant |
| Man in the Moon | a32d | 250 | 42 | 1.47 | 4.5x10^-5 | FDR-significant |
| Giant pushed sky up | b77a | 52 | -- | 2.44 | 3.6x10^-7 | Significant |

With nominal support:

| Rainbow road/bridge | i39 | 92 | 30 | 1.31 | 0.033 | Nominal |
| Sky originally close | b77 | 192 | 33 | 1.23 | 0.031 | Nominal |

All three primary survivors describe observable sky phenomena: a figure visible on the lunar surface, and the sky vault as a physical structure that was once close to the earth. They are observational, not narrative.

### 4.5 Complete Kill List

| Hypothesis | Control that killed it | Evidence |
|-----------|----------------------|---------|
| Serpent/dragon complex | Africa removal | Horned serpent OR: 1.79 -> 1.02 |
| Snake-to-dragon | Africa removal | Direction flipped |
| Earth-diver | Latitude control | Collapsed in partial correlation |
| Female sun | Measured admixture | OR flipped: 1.33 -> 0.978 |
| Sky originally close | Cubic geography | p = 0.07 at 9 polynomial terms |
| Giant pushes sky (initial) | Language family diversity | Austronesian cluster |
| Immortal Moon | Language family diversity | SE Asian cluster |

Six hypotheses killed, three surviving. The kills validate the methodology's discriminating power.

### 4.6 The Bonferroni Asymmetry

The measured-admixture scan produced a striking asymmetry: **18 positive-direction versus 247 negative-direction** Bonferroni survivors.

The 18 positive survivors (motifs more common in higher-admixture populations) are predominantly cosmogonic: creation narratives, lunar observation, sky structure, fire theft. The 247 negative survivors (motifs more common in lower-admixture populations, or equivalently, more common in populations closer to the Belt epicenter) are predominantly folk tales: fairy tales, animal fables, and social narratives mapping directly to the Aarne-Thompson-Uther international tale type index (Cinderella ATU 510A, Polyphemus ATU 1137, Cupid & Psyche ATU 425, Reynard the Fox cycle, Aesop's fables).

This asymmetry is not an artifact. It defines a global structure.

### 4.7 The Folk Tale Belt

The 247 negative-direction Bonferroni motifs concentrate in a contiguous geographic zone spanning longitude -30 to +120: West Africa through Europe, the Near East, Central Asia, and South Asia (Figure 1). We term this the "Folk Tale Belt."

| Zone | Longitude | Creation ratio | Dominant layer |
|------|-----------|---------------|----------------|
| Americas | -180 to -30 | 53.0% | Creation |
| **Folk Tale Belt** | **-30 to +120** | **3.8%** | **Folk tale** |
| East/SE Asia | +90 to +150 | 14-34% | Transitional |
| Oceania/Pacific | +150 to +180 | 68% | Creation |

Creation mythology is 14x more prevalent outside the Belt than inside it. Folk tale mythology is 14x more prevalent inside the Belt than outside it. The two layers are nearly perfectly complementary (Figure 2).

The Belt epicenter -- traditions with the highest folk tale density -- clusters at latitude 45.1, longitude 26.9: Bulgaria/Romania/Turkey. The top 25 traditions are exclusively Indo-European, Altaic, or Afrasian. This is the crossroads of Mediterranean, Black Sea, and Silk Road trade routes -- the zone where writing, long-distance trade, and institutional religion developed.

### 4.8 The Astronomical Split

To characterize the positive/negative asymmetry at finer resolution, we tested 192 astronomical motifs separately (Bonferroni across 192 tests). Results: 13 Bonferroni survivors, 38 FDR, 6.15x enrichment. The astronomical motifs split along the same fault line, but at the level of individual sky objects:

**Positive direction (observational):**

| Motif | Object | OR | p |
|-------|--------|-----|---|
| Giant pushed sky up | Sky vault | 2.44 | 3.6x10^-7 |
| Hole in firmament | Sky vault | 2.05 | 2.2x10^-6 |
| MW is snow-shoes track | Milky Way | 4.44 | 9.8x10^-5 |
| Figure on lunar disc | Moon | 1.43 | 3.1x10^-5 |
| Man in the Moon | Moon | 1.47 | 4.5x10^-5 |

**Negative direction (narrative):**

| Motif | Object | OR | p |
|-------|--------|-----|---|
| MW is spilled straw | Milky Way | 0.30 | 5.7x10^-14 |
| Ursa Major is a carriage | Ursa Major | 0.41 | 7.7x10^-7 |
| Dirt into Moon's face | Moon | 0.46 | 7.5x10^-6 |
| Pleiades are sieve for grain | Pleiades | 0.38 | 1.2x10^-4 |
| Orion is mowers | Orion | 0.39 | 2.7x10^-4 |

The positive motifs describe what is seen: "There is a figure on the Moon." "The sky was once close and got pushed up." "That bright band is a path someone walked." These require eyes, darkness, and time.

The negative motifs describe what is told: "Those seven stars are a bear being hunted." "That bright band is straw that spilled from a cart." "Those three stars are mowers in a field." These require language, metaphor, and cultural narrative.

**The Milky Way split** is the cleanest single result: "Snow-shoes track" (OR=4.44, positive, Bonferroni) versus "Spilled straw" (OR=0.30, negative, Bonferroni). A 15x odds ratio difference. Same stripe of light. Two completely different stories. One runs with the admixture gradient, the other against it.

**Ursa Major, Orion, and Pleiades** -- the three most culturally prominent constellations in Western astronomy -- are **uniformly negative-direction**. Every testable motif for each constellation trends against the admixture gradient. Constellation mythology is a Belt product.

### 4.9 The Dogon Test

To test whether the Belt is a geographic zone or a connectivity network, we examined the Dogon (West Africa, latitude 15.0, longitude -4.0, Niger-Kongo family) -- a population at the same longitude as the Belt epicenter but historically disconnected from Mediterranean/Silk Road trade networks.

Dogon astronomical motifs (8 of 192 present): 3 observational (sky-close, sky-earth marriage, fire from sky), 5 narrative (pestle touching sky, Pleiades as hen, spots on Moon, cosmic egg). Zero Belt constellation narratives (no Ursa Major, Orion, Milky Way-as-straw, Pleiades-as-sieve, Polaris-as-nail).

Jaccard similarity: Dogon to West African neighbors (Akan, Igbo, Yoruba) = 0.084. Dogon to European traditions = 0.043. The Dogon are twice as similar to their geographic neighbors as to European traditions at the same longitude.

The Belt is not defined by longitude. It is defined by trade-route connectivity. The Dogon share a longitude band with Bulgaria but share zero Belt constellation mythology because they were not on the trade network that carried it.

### 4.10 Scoring All 926 Traditions

We scored every tradition on the ratio of positive-Bonferroni motifs (deep observation layer, n=18) to negative-Bonferroni motifs (Belt narration layer, n=247). Traditions with fewer than 10 total motifs were excluded (866 scored).

| Category | N | Median ratio | Mean pos Bonf | Mean neg Bonf |
|----------|---|-------------|---------------|---------------|
| Belt | 377 | 0.021 | 1.4 | 35.1 |
| Non-Belt | 489 | 0.800 | 2.7 | 2.4 |

Mann-Whitney U: p = 2.54x10^-41. The distribution is bimodal: 150 non-Belt traditions score infinity (pure deep substrate, zero Belt motifs), while 146 Belt traditions score exactly zero (total overwrite, zero deep motifs).

**By language family** (median ratio, families with n >= 5):

| Family | N | Median ratio |
|--------|---|-------------|
| Escoaleut | 19 | 2.500 |
| Australian | 7 | 2.000 |
| Na-Dene | 35 | 1.750 |
| Austronesian | 77 | 1.667 |
| Algic | 30 | 1.000 |
| Uralic | 23 | 0.044 |
| Indoeuropean | 80 | 0.009 |
| Afrasian | 34 | 0.000 |

The gradient follows population history, not modern geography. Escoaleut and Na-Dene -- the deepest Beringian populations -- carry the most deep substrate. Indo-European, Afrasian, and North Caucasian -- the Belt's core language families -- carry the least.

The most overwritten individual traditions are South Asian populations at trade-route crossroads: Kashmiri (60.6% of all motifs are Belt-layer), Sindhi (56.5%), Tamil (50.6%), Nepali (44.8%). These are not traditions associated with any single religious reform. They sit at the intersection of every route that connected the Mediterranean to China. The overwrite correlates with network connectivity, not religious identity.

### 4.11 Jaccard Distance Analysis: The 81%

Pairwise Jaccard distances were computed across all 866 traditions using the full 2,138-motif matrix.

**Mantel tests** (all p = 0.001, the minimum achievable with 999 permutations):

| Comparison | Pearson r |
|-----------|----------|
| Mythology vs Geography | 0.385 |
| Mythology vs Language | 0.300 |
| Geography vs Language | 0.266 |

**Partial Mantel tests** (controlling for confounds):

| Test | r |
|------|---|
| Myth vs Geography, controlling Language | 0.332 |
| Myth vs Language, controlling Geography | 0.223 |

Geography predicts myth distance 50% better than language does after mutual control. Both are independently significant, but neither is dominant.

**Variance decomposition:**

| Source | R-squared |
|--------|-----------|
| Geography alone | 14.8% |
| Language alone | 8.9% |
| Both combined | 18.9% |
| Unique to geography | 10.0% |
| Unique to language | 4.2% |
| Shared | 4.8% |
| **Unexplained** | **81.1%** |

Geography and language together explain less than one-fifth of mythological variation. The remaining 81.1% is the signal that admixture partially captures.

**Myth distance by geographic distance:**

| Distance (km) | Mean Jaccard |
|-------------|-------------|
| 0-500 | 0.862 |
| 500-1,000 | 0.894 |
| 1,000-2,000 | 0.914 |
| 3,000-5,000 | 0.945 |
| 8,000-12,000 | 0.969 |
| 12,000-20,000 | 0.971 |

The decay is logarithmic. Close neighbors share ~14% of motifs; distant traditions share ~3%. There is no sharp boundary.

**Same versus different language family:**

| Category | Mean Jaccard | N pairs |
|----------|-------------|---------|
| Same family | 0.901 | 15,430 |
| Different family | 0.961 | 359,115 |

Sharing a language family reduces mythological distance by 6 percentage points. The within-family mean is still 0.901 -- sharing a language transmits little mythological content.

### 4.12 Pair Comparisons

The pair comparisons make the abstract statistics concrete:

| Pair | Jaccard | Geo (km) | Same lang? | Interpretation |
|------|---------|----------|-----------|----------------|
| Sumer -- Akkad/Babylon | 0.702 | 288 | No | Succession: geographic neighbors, related traditions |
| India -- Persia | 0.859 | 2,469 | Yes | Same family, different editorial history |
| **Sumer -- Persia** | **0.976** | **754** | No | **Geographic neighbors, mythological strangers** |
| **Guarani -- Tlingit** | **0.925** | **11,809** | No | **Distant deep substrate: more similar than either to Belt** |
| Guarani -- Greek | 0.985 | 10,730 | No | Deep substrate vs total overwrite |
| Dogon -- Greek | 0.970 | 3,750 | No | Same longitude, different networks |
| Dogon -- Akan | 0.895 | 984 | Yes | Regional neighbors |
| Samoa -- Palestine | 0.982 | 16,334 | No | Maximum mythological distance |

**Sumer and Persia** are 754 km apart -- closer than New York to Chicago -- yet share almost no mythology (Jaccard 0.976). The Zoroastrian reform (circa 1200-1000 BCE), which is documented in the Avestan texts themselves (Yasna 30.3, 32.8), made geographic neighbors into mythological strangers.

**Guarani and Tlingit** are 11,809 km apart, in different hemispheres, speaking languages from unrelated families. Yet they share more mythology with each other (Jaccard 0.925) than either shares with any geographically adjacent Belt tradition. The deep substrate connects them in a way that neither geography nor linguistic affiliation predicts.

These pairs are inexplicable under a diffusion-only model. Geographic proximity should predict similarity; linguistic relatedness should predict similarity. Neither does, for these pairs. What does predict it is position relative to the Belt overwrite: traditions that escaped the overwrite resemble each other regardless of distance.

---

## 5. Discussion

### 5.1 Three Findings

This study yields three findings of decreasing specificity and increasing structural importance:

**Finding 1: Admixture-mythology correlation.** Three cosmological motifs survive all seven controls, with 8.56x enrichment over chance across 1,552 simultaneous tests. The signal is real. What remains undetermined is whether it reflects direct Neanderthal-to-modern cultural transmission during the admixture events (~50-60 kya), or whether both admixture and mythology track a common population tree.

**Finding 2: The Folk Tale Belt.** The 18/247 asymmetry reveals a global structure: a contiguous zone of folk tale diffusion spanning West Africa through South Asia that has overwritten older cosmological substrate. This structure was not hypothesized in advance; it emerged from the data. The Belt corresponds to the literate civilizational corridor of the Old World -- the zone where writing, long-distance trade, and institutional religion developed.

**Finding 3: The 81%.** Geography and language together explain 18.9% of mythological variation. The remaining 81.1% tracks something that neither geographic distance nor language family membership captures. The admixture correlation from Finding 1 is a partial window into this unexplained variance -- it captures a slice of the deep population structure that drives mythological differentiation.

### 5.2 What the Admixture Correlation Is Not

This correlation does not establish that Neanderthals possessed or transmitted specific myths. Two mechanisms produce the same statistical signature:

**Contact hypothesis.** Neanderthal groups transmitted cosmological concepts during admixture events. These were carried through subsequent migrations, producing a gradient that tracks the admixture gradient.

**Shared ancestry hypothesis.** The motifs and admixture both trace a common population tree. Populations that diverged earlier carry more divergent mythology and, through drift and selection, different admixture levels.

Distinguishing these requires independent phylogenetic dating of the surviving motifs (d'Huy 2013, 2016). Dates exceeding 50 kya would support the contact hypothesis.

### 5.3 The Belt as Network, Not Geography

The Dogon test (Section 4.9) establishes that the Folk Tale Belt is defined by trade-route connectivity, not longitude. The Dogon sit at longitude -4, within the Belt's geographic band, yet carry zero Belt constellation narratives and cluster with their West African neighbors rather than with European traditions at the same longitude. The Belt is a network that carried folk tales along the Mediterranean, Silk Road, and Indo-European expansion corridors. Populations not connected to this network -- regardless of their longitude -- retained older substrate.

This reframes the 247 negative-direction motifs. They are not "motifs associated with low admixture." They are motifs that diffused along a specific trade network within the last 5,000-10,000 years, overwriting whatever was present before. The admixture correlation captures the negative image of this overwrite: the admixture gradient runs roughly perpendicular to the Belt's diffusion axis, creating an apparent association.

### 5.4 The Observation-Narration Distinction

The astronomical split (Section 4.8) reveals that the positive/negative divide corresponds to a cognitive distinction. Positive-direction motifs describe observations: "There is a figure on the Moon," "The sky was once close." Negative-direction motifs describe narratives projected onto observations: "Those stars are a carriage," "That band is spilled grain."

The same sky object can carry both layers. The Moon carries "Figure on lunar disc" (positive, OR=1.43) and "Dirt thrown into Moon's face" (negative, OR=0.46). The Milky Way carries "Snow-shoes track" (positive, OR=4.44) and "Spilled straw" (negative, OR=0.30). The observation persists; the narrative overlays differ.

This suggests a three-layer model of sky mythology:
- **Layer 1** (Observation, >10 kya): What you see. Correlates with admixture.
- **Layer 2** (Narration, ~5-10 kya): What you tell about what you see. Belt-internal.
- **Layer 3** (Calculation, ~5 kya): Precessional mathematics. Belt-internal.

The precessional number system identified by de Santillana and von Dechend (1969) -- 72, 432, 2160, 25920 -- appears exclusively in Belt traditions (Sumerian King List, Hindu yugas, Norse Valhalla, Egyptian decans, Kabbalistic names). No tradition outside the Belt uses these specific numbers. The encoding is real but Bronze Age, not Paleolithic.

### 5.5 The Pareidolia Objection

The most immediate objection to "Man in the Moon" as a finding is that it is pareidolia -- the universal human tendency to perceive faces in ambiguous visual stimuli. Every human has the same face-detection hardware. Every human sees the same lunar maria. The motif should therefore be everywhere equally.

It is not. After removing Africa, controlling for geography through cubic polynomials, controlling for winter darkness, and replacing a proxy with measured genetic data, populations with slightly more Neanderthal ancestry are still more likely to carry this motif (OR=1.47, p=4.5x10^-5, Bonferroni-significant across 1,546 tests). If pareidolia alone explained the distribution, admixture would have no predictive power after geographic controls. It does.

The resolution is that pareidolia predicts the *perception* but not the *persistence*. Every human population presumably perceives a figure on the lunar disc. Not every population maintains a mythological motif about it. The deep-layer populations kept the raw observation as mythology ("there is a figure on the Moon"). The Belt populations replaced it with narrative overlays ("someone threw dirt in the Moon's face," OR=0.46; "the Moon married a toad," OR=0.27). Same stimulus, different cultural response. The perception is biology. The decision to preserve it as a motif or replace it with a narrative is culture. And that cultural decision tracks population structure.

The same pattern holds for all three surviving motifs. Everyone experiences the sky as distant -- not everyone preserved the narrative that it was once close and a giant pushed it up. Everyone sees the Milky Way -- not everyone called it a path someone walked rather than grain that spilled from a cart (15x odds ratio difference on the same sky object). The observation is universal. The mythology about the observation is not. The admixture correlation is a finding about which populations preserved raw observations versus which populations replaced them with narrative overlays.

### 5.6 The Structural Asymmetry

The 18/247 asymmetry demands interpretation beyond the Belt. If the Belt diffusion explains the 247 negative motifs, what explains the 18 positive? Why are cosmological motifs positively associated with admixture rather than simply uncorrelated?

Three non-exclusive possibilities:

1. **The admixture gradient indexes isolation from the Belt.** Populations with higher admixture (East Asian, Oceanian) are also, on average, farther from the Belt epicenter. The positive association may partially reflect preservation by isolation.

2. **The observation layer is genuinely older.** If cosmological observations were made by early modern human populations before the Belt formed, and if these observations were partially lost inside the Belt through folk-tale overwrite, then surviving presence would correlate with any variable that tracks pre-Belt population structure -- including admixture.

3. **Some transmission occurred during the admixture events.** The contact hypothesis cannot be ruled out for the lunar motifs specifically. The Moon is the most salient nocturnal sky object. If Neanderthal populations possessed lunar observation traditions (consistent with their enlarged occipital lobes suggesting enhanced visual processing; Pearce et al. 2013), these could have been transmitted alongside genetic material.

The data cannot distinguish these possibilities. What it establishes is that the positive cluster is not random: it is thematically coherent (cosmological observation), geographically structured (outside the Belt), and statistically robust (surviving all controls).

### 5.7 Implications for Comparative Mythology

The 81% unexplained variance has implications for the field. If mythology were primarily transmitted through linguistic diffusion, language family membership would explain most variation. It explains 4.2% uniquely. If mythology spread through geographic contact, proximity would explain most. It explains 10% uniquely. The dominant mode of mythological transmission is neither linguistic nor geographic but demographic -- tracking population splits that predate modern language families and that geographic distance only partially captures.

This is consistent with d'Huy's phylogenetic dating results, which place specific motif divergences at 10-30 kya -- older than any surviving language family but younger than the Out-of-Africa dispersal. The mythology tree diverged when the population tree diverged. Language families have since reshuffled the surface, and trade networks have overlaid the Belt, but the deep structure persists beneath both.

### 5.8 Limitations

1. **Geographic assignment granularity.** Median distance from tradition to nearest reference population was 580 km. In undersampled regions, this introduces noise.

2. **Binary motif coding.** The Berezkin catalogue records presence/absence, not elaboration or centrality.

3. **Population-level inference.** A single admixture value is assigned per tradition. Within-tradition genetic heterogeneity is not captured.

4. **Temporal resolution.** Both mythological and genetic data represent present-day distributions. Transmission events are not directly observed.

5. **Belt definition.** The Folk Tale Belt boundaries are operationalized by longitude for quantitative analysis but are more accurately defined by trade-network connectivity, which we do not directly measure.

---

## 6. Figures

**Figure 1.** The Folk Tale Belt. Three-panel view: (A) Creation layer -- 18 positive-direction Bonferroni motifs mapped by tradition. Concentrated in the Americas and Pacific. (B) Folk tale layer -- 247 negative-direction Bonferroni motifs. Concentrated in the Belt zone (longitude -30 to +120). The epicenter (Bulgaria/Romania/Turkey) is visible as the densest cluster. (C) The split -- ratio of creation to folk tale motifs per tradition. Blue = creation dominant, red = folk tale dominant. The boundary is sharp. [three_panel_split.png]

**Figure 2.** The boundary by longitude. Creation ratio (positive Bonferroni / total Bonferroni) by 30-degree longitude bins. The Americas and Pacific exceed 0.5 (creation dominant). The Belt zone drops below 0.05 (folk tale dominant). The transition zone (East/Southeast Asia, +90 to +150) is intermediate. [the_boundary.png]

**Figure 3.** Geographic split map. Upper panel: each tradition plotted by coordinates, colored by creation ratio (blue=creation, red=folk tale), sized by total Bonferroni motif count. Lower panel: mean creation vs folk tale motif count by longitude bin. [the_split_map.png]

---

## 7. Future Directions

1. **Phylogenetic dating of surviving motifs.** Apply d'Huy-style methods to Man in the Moon, Figure on lunar disc, and Giant pushed sky up. Dates >50 kya would support the contact hypothesis.

2. **Characterizing the 81%.** The unexplained variance is consistent with deep population structure. Joint analysis of the Jaccard distance matrix with genetic distance matrices (from Iasi et al. or the 1000 Genomes Project) could determine whether mythology correlates more strongly with population genetics than with geography or language, and whether a partial Mantel test against genetic distance absorbs the unexplained variance.

3. **The transformation pathway.** Inside the Belt, creation motifs that survived the folk-tale overwrite (cosmic egg, cosmic sacrifice, personified death, sinners in other world, search for immortality) became the raw material of organized religion. The succession from Sumer through Babylon, Persia, and Palestine is traceable in the Berezkin data, where reform traditions (Zoroastrianism, Josiah's Deuteronomist reform) show measurably less deep substrate than conservative traditions (India) or outside-Belt controls (Samoa, Tonga, Tlingit). This is the subject of a companion paper.

---

## 8. Data and Code Availability

All analysis scripts (Python 3, pandas, numpy, scipy, scikit-learn) and complete results are available at: https://github.com/Patrickschell609/neanderthal-sky-mythology [to be created upon submission]

Scripts:
- `eyeball_test.py` -- initial 8-motif analysis
- `full_scan.py` -- 2,138-motif scan (proxy)
- `non_african_scan.py` -- non-African subset (proxy)
- `iasi_definitive_test.py` -- definitive test (Iasi 2024 measured admixture)
- `global_ratio_map.py` -- all 926 traditions scored
- `jaccard_phylogeny.py` -- Jaccard distance matrix, Mantel tests, clustering

Data sources:
- Berezkin Analytical Catalogue (Berezkin 2015): 926 x 2,138 binary matrix
- Iasi et al. 2024 measured admixture: 2,118 individuals, 149 populations
- SGDP metadata (Mallick et al. 2016): 300 genomes, 142 populations

---

## References

Berezkin, Y. (2015). Spread of folklore motifs as a proxy for information exchange: Contact zones and borderlines in Eurasia. *Trames*, 19(1), 3-26.

de Santillana, G. & von Dechend, H. (1969). *Hamlet's Mill: An Essay Investigating the Origins of Human Knowledge and Its Transmission through Myth*. Gambit.

d'Huy, J. (2013). A phylogenetic approach of mythology and its archaeological consequences. *Rock Art Research*, 30(1), 115-118.

d'Huy, J. (2016). The evolution of myths. *Scientific American*, 315(6), 62-69.

d'Huy, J. (2020). Cosmological myths encode the structure of the universe. *Proceedings of the National Academy of Sciences*, 117(44), 27312-27318.

Hoffmann, D.L., et al. (2018). U-Th dating of carbonate crusts reveals Neandertal origin of Iberian cave art. *Science*, 359(6378), 912-915.

Iasi, L.N.M., et al. (2024). Neandertal ancestry through time: Insights from genomes of ancient and present-day humans. *Nature*, 632, 816-822.

Jaubert, J., et al. (2016). Early Neanderthal constructions deep in Bruniquel Cave in southwestern France. *Nature*, 534, 111-114.

Mallick, S., et al. (2016). The Simons Genome Diversity Project: 300 genomes from 142 diverse populations. *Nature*, 538(7624), 201-206.

Pearce, E., Stringer, C., & Dunbar, R.I.M. (2013). New insights into differences in brain organization between Neanderthals and anatomically modern humans. *Proceedings of the Royal Society B*, 280(1758), 20130168.

Witzel, E.J.M. (2012). *The Origins of the World's Mythologies*. Oxford University Press.

Zilhao, J., et al. (2010). Symbolic use of marine shells and mineral pigments by Iberian Neandertals. *Proceedings of the National Academy of Sciences*, 107(3), 1023-1028.

---

## Supplementary Materials

### Table S1: All 265 Bonferroni-significant motifs (measured admixture, non-African subset)

See: `iasi_measured_scan_results.csv`

### Table S2: Complete kill list

| Hypothesis | Stage killed | Mechanism | Evidence |
|-----------|-------------|-----------|---------|
| Serpent/dragon complex | Africa removal | Africa/non-Africa contrast | Horned serpent OR: 1.79 -> 1.02 |
| Snake-to-dragon | Africa removal | Direction flipped | OR reversal |
| Cloud serpent | Africa removal | Lost significance | p: 0.005 -> 0.042, not FDR |
| Earth-diver | Latitude control | Latitude gradient | Collapsed in partial correlation |
| Cosmic hunt | Direction check | African motif (validates method) | OR=0.59, p=0.0002 |
| Giant pushes sky (initial) | Language families | Austronesian cluster | Single family |
| Immortal Moon | Language families | SE Asian cluster | Regional |
| Sky originally close | Cubic geography | Geographic polynomial | p=0.07, 9 terms |
| Female sun | Measured admixture | Regional encoding | OR flipped: 1.33 -> 0.978 |

### Table S3: Global tradition scores (all 926 traditions)

See: `global_ratio_all_926.csv`, `global_ratio_filtered.csv`

### Table S4: Jaccard distance matrix and Mantel test details

See: `jaccard_distances.npy`, `geo_distances.npy`, `tradition_names.npy`

---

*Correspondence: schellcodenj@gmail.com*
*GitHub: Patrickschell609*
