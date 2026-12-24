# Input access, attribution and redistribution

Use this guide to identify the exact inputs, provider downloads and access conditions. The public repository includes the input manifests and code. Study data, historical caches and fitted checkpoints are supplied separately when authorized.

## What one task needs

```sh
python -m seqnetexpr.inputs
python -m seqnetexpr.inputs --task rice_leaf_a --files
python -m seqnetexpr.inputs --task human_a --comparisons --files
```

The first command validates [the source register](../configs/input_sources.csv) against four original manifests. The other commands list the expected paths and SHA-256 values for the selected species without running an experiment.

| Collection | Entries | What is counted |
|---|---:|---|
| [bundle](../configs/assets.json) | 184 | Expected prepared inputs and source snapshots from the study archive |
| [raw](../configs/private_expression_files.json) | 5 | Two restricted crayfish matrices, two upstream zebrafish Bgee archives, and GTEx v11 |
| [genome](../configs/genomes.csv) | 22 | Reference sequences, annotations, proteins and full networks with provider URLs, plus the identity of the pinned NCBI mapping |
| [analysis](../configs/analysis_recipes.json) | 22 | Non-Python recipe inputs and historical quality checks |

The 233 entries count files by collection. An annotation can be listed both as a prepared file and as a provider download. Encoder files have a [separate weight manifest](weight_terms.md). Tissues and cohorts may share features and partitions. The paired label check for human B or mouse B requires both species.

## How to supply missing files

For an authorized copy of an **assembled** file, preserve the installed path in the register under an external directory, such as `../approved/new_rice/prepared/candidate_labels.tsv`. After initializing a new work tree, use the same task selector for restore and verification.

```sh
python -m seqnetexpr.assets restore --root ../run --task rice_leaf_a --source ../approved
python -m seqnetexpr.assets verify --root ../run --task rice_leaf_a
```

The installer checks the bytes of each existing or externally supplied input. Copy externally obtained files to their manifest paths before restoring them. Use the [original preparation programs](preparation.md) in a separate scratch directory for rebuilding labels and graphs. Check node order, graph edges, releases and access conditions before replaying a native run.

### Human 3 kb baseline

This one preparatory step reads the GTEx v11 gene ID column from the original compressed matrix. The 26 reference tasks use their prepared labels. Run **one** of these in a comparison workspace initialized by `python -m seqnetexpr.comparisons init --root ../study`. The first command requests the [official matrix](https://storage.googleapis.com/adult-gtex/bulk-gex/v11/rna-seq/GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_tpm.gct.gz) with resumable HTTPS curl. The second takes a local file. A directory or the historical restricted ZIP can also be supplied to the second command.

```sh
python -m seqnetexpr.assets expression --root ../study/all --download-gtex
python -m seqnetexpr.assets expression --root ../study/all --gtex-only --source ../GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_tpm.gct.gz
```

Only the gzip matching the recorded 2,637,294,603 bytes and SHA-256 is accepted. Allow space for the partial transfer and verified installation. Use `--crayfish-only` to restore the [two original crayfish matrices](reproduction.md#original-crayfish-expression-files) or `--bgee-only` for the [two zebrafish Bgee archives](preparation.md#zebrafish-source-snapshots). For full five-file reconstruction, install GTEx using the official download or provide an authorized archive of all five files.

## Source register

Each file can have multiple sources. Follow the conditions for every component. The following handling codes are project recommendations for preparing a release. They do not grant rights.

- **credit** indicates an attribution or reuse statement at the source. Check included third-party content separately.
- **academic** indicates an academic-use statement. Refer users to the provider.
- **provider** means direct users to the source and keep the raw file out of any public bundle pending a file-level check.
- **hold** means keep the material private pending a decision on its release or documentation of its provenance.

| Source ID | Evidence or local provenance | Handling | What to preserve |
|---|---|---|---|
| `gtex` | [GTEx v11](https://gtexportal.org/home/downloads/adult-gtex/) | provider | Bulk RNA-SeQC v2.4.3 TPM dated 2025-08-22. Use the specified public file and credit GTEx. No controlled data are requested. |
| `hpa` | [Human Protein Atlas v25.1](https://www.proteinatlas.org/about/licence) | credit | HPA-owned content is CC BY 4.0. Credit HPA and check external material separately. Use the archived tissue TSV version. |
| `atlas` | [EMBL-EBI Expression Atlas](https://www.ebi.ac.uk/gxa/licence.html) | credit | CC BY 4.0 for the Atlas website material. Credit each originating study. Check deposited third-party files separately. |
| `bgee` | [Bgee processed expression and experiment annotations](https://www.bgee.org/download/processed-expression-values) | credit | CC0 as stated on the download page. The two archived Bgee v15.2 files supply processed bulk RNA-seq values and annotations. Cite Bgee and the source experiment ENA ERP121186. |
| `canales` | [Canales et al. (2020), PRJNA629977](https://doi.org/10.1186/s12870-020-02590-2) | credit | Article CC BY 4.0. Check the credits for individual supplementary items. The read-run metadata have a separate origin. |
| `deepcre` | [deepCRE plant count tables](https://www.nature.com/articles/s41467-024-47744-0) | provider | Credit Peleke et al. and retain the original eight count tables. The article or software licence alone does not establish the licence for each archived count file. |
| `string` | [STRING v12.0 and v12.5](https://www.string-db.org/cgi/access?footer_active_subpage=licensing) | credit | CC BY 4.0. Cite STRING. Disclose score filtering, ID remapping and conversion into edges. Check uploaded material and other sources separately. |
| `regnetwork` | [RegNetwork 2025 core TF-target](https://www.zpliulab.cn/RegNetwork/home) | academic | Academic research access. Contact provider for commercial licensing. No general redistribution of source tables or mapped graphs assumed. |
| `plantregmap` | [PlantRegMap Regulation merged](https://plantregmap.gao-lab.org/download.php) | provider | Use the species-specific merged file. No general permission to redistribute source or mapped TF networks established. |
| `tflink` | [TFLink zebrafish v1.0](https://tflink.net/download/) | provider | Use the Danio rerio All simple-format file. Public access alone does not clear republication of source or mapped network. |
| `ensembl` | [Ensembl / Ensembl Plants / BioMart](https://www.ensembl.org/info/about/legal/disclaimer.html) | credit | Ensembl-generated data are unrestricted. Check source-specific third-party conditions. Cite release and preserve stable IDs. |
| `gencode` | [GENCODE 49 and M38](https://www.gencodegenes.org/pages/data_access) | provider | Fetch the pinned reference and basic annotation from the release links. Keep assembly and release together. |
| `ncbi` | [NCBI gene mapping and run metadata](https://www.ncbi.nlm.nih.gov/home/about/policies/) | provider | Use the archived snapshot of each mapping. The original zebrafish mapping is available in the private repository. Respect submitter rights and credit NCBI and the originating dataset. |
| `refseq` | [NCBI RefSeq FALCON_Pclarkii_2.0](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_040958095.1/) | provider | Use GCF_040958095.1. Check NCBI terms and submitter rights. This source does not cover the group cohorts. |
| `rapdb` | [RAP-DB IRGSP-1.0](https://rapdb.dna.naro.go.jp/download/irgsp1.html) | provider | Use the original RAP-MSU release dated 2022-09-01. Check redistribution terms before including the conversion table. |
| `zfin` | [ZFIN identifiers](https://zfin.org/downloads) | provider | Use the 2026-10-27 gene and Ensembl ID mapping snapshot. Confirm distribution scope before including files. |
| `mapping` | [B73 cross-assembly mappings](../research/cross_species_v2/network_sources/build_final_networks.py) | hold | Check provenance of both archived conversion files. Preserve v3 to NAM5 for TF and v4 to v5 for PPI. Do not infer a specific provider from column names. |
| `cohortA` | [Group cohort A](../docs/preparation.md) | hold | Restricted group expression, derived labels and membership. Retain the 411-column task separately from the 400-individual analysis. |
| `cohortB` | [Group cohort B](../docs/preparation.md) | hold | Restricted group expression and derived labels. Retain the 50-sample B definition. |
| `groupmap` | [Group-submitted protein mapping](../docs/preparation.md) | hold | Check rights to share uploaded proteins, representative gene lists and mapping metadata separately from STRING scores. |
| `enformer` | [Enformer derived reference features](../docs/weight_terms.md) | provider | These are derived feature matrices. Verify the input sources and retain model attribution independently of any permission to share the model. |

### Task and file attribution

Cite the originating study, accession, release, retrieval source and transformations. Include a link to the applicable [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) or [CC0](https://creativecommons.org/publicdomain/zero/1.0/) terms. Keep third-party notices with any authorized copy. The [task registry](../configs/tasks.csv) gives the target tissue or cohort.

| Original source | Inputs used here |
|---|---|
| Human and mouse | GTEx v11, [HPA tissue RNA](https://www.proteinatlas.org/about/download), mouse [E-GEOD-70484](https://www.ebi.ac.uk/gxa/experiments/E-GEOD-70484) and [E-MTAB-2801](https://www.ebi.ac.uk/gxa/experiments/E-MTAB-2801) |
| Four non-rice plants | Original [deepCRE](https://github.com/NAMlab/DeepCRE) counts for A. For B use maize [E-MTAB-8628](https://www.ebi.ac.uk/gxa/experiments/E-MTAB-8628), Arabidopsis [E-GEOD-38612](https://www.ebi.ac.uk/gxa/experiments/E-GEOD-38612), sorghum [E-MTAB-4400](https://www.ebi.ac.uk/gxa/experiments/E-MTAB-4400) and [E-MTAB-5956](https://www.ebi.ac.uk/gxa/experiments/E-MTAB-5956), tomato [PRJNA629977](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA629977) with Canales et al. supplement 2 |
| Rice and zebrafish | [E-MTAB-2037](https://www.ebi.ac.uk/gxa/experiments/E-MTAB-2037), [E-ERAD-475](https://www.ebi.ac.uk/gxa/experiments/E-ERAD-475) and Bgee [ERP121186](https://www.ebi.ac.uk/ena/browser/view/ERP121186). Retain the original group selection and aggregation |
| Regulatory networks | RegNetwork 2025 human and mouse core TF-target tables. PlantRegMap merged tables for Ath, Zma, Sly, Sbi and Osj. TFLink Danio rerio All v1.0. Remap IDs and preserve edge direction using [the archived builders](preparation.md#genomes-annotation-and-network-sources) |
| PPI networks | [STRING downloads](https://string-db.org/cgi/download) with the archived filtering and mappings. Retain the submitted crayfish mapping separately. Do not infer rights to data provided by the group from STRING terms |

## Restricted study inputs

Contact the authors about access to crayfish group data, mixed-source processed networks, historical prediction tables and exact feature caches. Availability depends on the applicable permissions and the selected study task. A file name or digest in the public manifests identifies a historical input.
