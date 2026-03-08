# Neanderthal Admixture Predicts Mythological Variation

**A computational analysis of 2,138 motifs across 926 traditions**

Patrick Schell | Submarine Intelligence Research Group | March 2026

---

## Summary

This study reports the first systematic computational test of whether Neanderthal admixture variation predicts mythological motif distributions. Using the Berezkin Analytical Catalogue (926 traditions, 2,138 motifs) cross-referenced against measured Neanderthal ancestry from Iasi et al. (2024), we find:

1. **8.56x enrichment** over chance expectation after Bonferroni correction across 1,552 motifs, with three cosmological motifs surviving all controls (lunar observation, sky vault structure)

2. **The Folk Tale Belt** -- an unexpected asymmetry of 18 positive vs 247 negative Bonferroni survivors reveals a global diffusion zone (longitude -30 to +120) where folk tales have overwritten older cosmological substrate

3. **81% of mythological variation is unexplained** by geography and language combined (Mantel tests, p<0.001). Geographic neighbors separated by editorial reform (Sumer-Persia: 754 km, Jaccard 0.976) share almost no mythology, while traditions 11,809 km apart across different hemispheres (Guarani-Tlingit: Jaccard 0.925) share more than either shares with adjacent Belt traditions

## Key Findings

### Three Surviving Motifs (all controls passed)

| Motif | Traditions | Language Families | OR | p-value |
|-------|-----------|------------------|-----|---------|
| Figure on lunar disc | 332 | 51 | 1.43 | 3.1e-05 |
| Man in the Moon | 250 | 42 | 1.47 | 4.5e-05 |
| Giant pushed sky up | 52 | -- | 2.44 | 3.6e-07 |

### Controls Applied
- Africa removal
- Linear, quadratic, and cubic geographic polynomials
- Winter darkness hours
- Measured admixture (Iasi et al. 2024) replacing geographic proxy
- Bonferroni correction across 1,546+ simultaneous tests
- Language family diversity (30-51 families per motif)
- Beringia bi-hemispheric distribution

### Kill List (methodology validated by these kills)
- Serpent/dragon complex -- killed by Africa removal
- Female sun -- killed by measured admixture (OR flipped)
- Sky originally close -- killed at cubic geography
- Earth-diver -- killed by latitude control

## Repository Structure

```
paper/          Manuscript (Markdown)
figures/        Publication figures (PNG)
scripts/        All analysis scripts (Python 3)
results/        Output CSVs from analyses
data/           Data source documentation
```

## Scripts

| Script | Description |
|--------|-------------|
| `eyeball_test.py` | Initial 8-motif hypothesis test |
| `mantel_test.py` | Mantel test and logistic regression framework |
| `full_scan.py` | Full 2,138-motif scan (geographic proxy) |
| `non_african_scan.py` | Non-African subset scan (proxy) |
| `iasi_definitive_test.py` | Definitive test with Iasi 2024 measured admixture |
| `dogon_astro_analysis.py` | Dogon astronomical profile analysis |
| `global_ratio_map.py` | All 926 traditions scored on observation/narration ratio |
| `jaccard_phylogeny.py` | Jaccard distance matrix, Mantel tests, clustering |
| `succession_chain.py` | Near Eastern succession chain analysis |

## Data Sources

- **Berezkin Analytical Catalogue** (Berezkin 2015): 926 x 2,138 binary motif matrix. Available from the [Berezkin database](http://www.ruthenia.ru/folklore/berezkin/).
- **Iasi et al. 2024**: Measured Neanderthal ancestry for 2,118 present-day individuals across 149 populations. Published in *Nature* 632, 816-822. Data available from [Dryad](https://doi.org/10.5061/dryad.zw3r228gg).
- **SGDP** (Mallick et al. 2016): 300 genomes, 142 populations. Available from the [Simons Genome Diversity Project](https://www.simonsfoundation.org/simons-genome-diversity-project/).

## Requirements

```
python >= 3.8
pandas
numpy
scipy
scikit-learn
```

## Citation

```
Schell, P. (2026). Neanderthal Admixture Predicts Mythological Variation:
A Computational Analysis of 2,138 Motifs Across 926 Traditions.
Preprint. https://github.com/Patrickschell609/neanderthal-sky-mythology
```

## License

MIT

## Contact

schellcodenj@gmail.com | GitHub: [@Patrickschell609](https://github.com/Patrickschell609)
