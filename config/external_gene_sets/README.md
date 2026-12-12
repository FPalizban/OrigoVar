External pediatric ALL gene sets (Brady et al., Nat Genet 2022, supplementary tables),
one HGNC symbol per line. The concordance step validates every list against GENCODE
gene names and skips any list where < 50% of entries are gene symbols.

Lists from the previous analysis that were dropped:
* brady_ALL_driver_putative_driver_genes / recurrently_altered_pathway_genes:
  parsed text, not genes (ACADEMIC.OUP.COM, ARTICLE, BLOOD, CHEMOKINE ...).
* somatic_SNV_indel / somatic_catalog / any_core_catalog: mostly protein changes (A1007T ...).
* somatic_SV_genes: 20,747 entries (most of the genome) - not informative as a set.
To add a curated list (e.g. the driver table re-extracted as symbols), drop a .txt here.
