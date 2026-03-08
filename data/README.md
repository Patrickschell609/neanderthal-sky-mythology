# Data Sources

The source datasets are not included in this repository due to licensing. They are freely available from the original authors:

## Berezkin Analytical Catalogue
- **Citation**: Berezkin, Y. (2015). Spread of folklore motifs as a proxy for information exchange. *Trames*, 19(1), 3-26.
- **Access**: http://www.ruthenia.ru/folklore/berezkin/
- **Format**: 926 traditions x 2,138 motifs, tab-separated CSV
- **File used**: `berezkin_new.csv`

## Iasi et al. 2024 Measured Admixture
- **Citation**: Iasi, L.N.M., et al. (2024). Neandertal ancestry through time. *Nature*, 632, 816-822.
- **Access**: https://doi.org/10.5061/dryad.zw3r228gg
- **Format**: 2,118 individuals, 149 populations, continuous Neanderthal ancestry estimates
- **File used**: `Meta_Data_individuals.csv`
- **Column used**: `estimate_all_admixfrog_NEA`

## SGDP Metadata
- **Citation**: Mallick, S., et al. (2016). The Simons Genome Diversity Project. *Nature*, 538(7624), 201-206.
- **Access**: https://www.simonsfoundation.org/simons-genome-diversity-project/
- **Format**: 300 genomes, 142 populations
- **File used**: `SGDP_metadata.txt` (latin-1 encoding)

## Reproducing the Analysis

1. Download the three source files listed above
2. Place them in the expected directory structure (see scripts for paths)
3. Run scripts in order: `eyeball_test.py` -> `full_scan.py` -> `non_african_scan.py` -> `iasi_definitive_test.py` -> `global_ratio_map.py` -> `jaccard_phylogeny.py`
