# Prepare an unregistered species for SeqNetExpr

This guide covers the sequence and network inputs for **training a new expression predictor**. The archived results come from models fitted separately by task. A pretrained DNA encoder alone does not supply a calibrated expression prediction for a new species.

## 1. Fix the biological target and identifiers

Choose one assembly, one compatible annotation release, and the tissue, stage or cohort whose expression you want to predict. Record these choices alongside the sample list, quantification units, transform and network release. Do not mix expression from unmatched tissues simply to increase the sample count.

Use a genomic FASTA and one row per annotated gene. For the protein-coding study, take the gene feature and its protein-coding biotype from the GTF or GFF3. Convert the annotation to [genes.tsv](../examples/new_species/genes.tsv). GTF often uses `gene_id` and GFF3 may use `ID` or `gene_id`. Resolve aliases before the join. Preserve the full stable identifier unless a version map has been verified to be one-to-one. A dot can be part of a biological symbol. Reconcile chromosome names with the FASTA header up to its first whitespace.

Select genes with reliable coordinates and expression for supervision. Include additional sequence-available genes if they provide neighbors in the prior network. Keep isolated labeled genes. A missing label is different from a measured zero. Keep one strand and one coordinate pair per node and resolve duplicated gene records before preparation. If only transcript records are available, define and record a transcript choice first. A transcript-specific anchor changes the biological question.

## 2. Locate the two sequence windows

The TSS marks the start of transcription and the TTS marks its end. We use annotated gene boundaries as proxies for these sites. An ATG, a stop codon or an exon-only transcript gives different coordinates. Use the genomic sequence at both boundaries. No splicing is applied to the extracted sequence.

Let `S` and `E` be the **1-based inclusive** start and end reported in the annotation, with `S <= E` on both strands. Set `L = S - 1` and `R = E`. The formulas below use Python slices, with the right endpoint excluded. Before slicing, clip to the contig and pad out-of-range bases at the corresponding end of each window with N. Never allow a negative index to wrap around to the end of a chromosome.

| Strand | First 3,000 bases around TSS | Last 3,000 bases around TTS |
|---|---|---|
| + | `genome[L-2000 : L+1000]` | `genome[R-1000 : R+2000]` |
| − | `RC(genome[R-1000 : R+2000])` | `RC(genome[L-2000 : L+1000])` |

`RC` denotes reverse complement. On the minus strand the TSS is at the higher genomic coordinate. Orient the two windows separately and append TTS after TSS. Keep both copies when the windows overlap. Never insert a spacer. The input offsets are −2,000 through +999 for the TSS block and −1,000 through +1,999 for the TTS block. Offsets are relative to the boundary with zero denoting the first position after that boundary in transcriptional direction.

**Worked example.** A gene spans bases 5,001–9,000 in the annotation. On the plus strand, take bases 3,001–6,000 and 8,001–11,000, both inclusive. On the minus strand, use the reverse complement of 8,001–11,000 first and the reverse complement of 3,001–6,000 second. The flanking sequence in the two cases is identical in genomic space. Its order and orientation differ.

### Use the same coordinates with a registered assembly

All nine species and custom inputs share the [window builder](../seqnetexpr/coordinates.py). For an installed reference, provide a tab-separated file with one column named `gene_id` and one exact annotation identifier per row, in the desired order. Include all selected graph nodes. For example, to prepare maize sequences after installing the reference in your workspace, run

```sh
python -m seqnetexpr.coordinates --root ../study/all --species zea --ids ../maize_ids.tsv --out ../maize-6kb
```

Choose `human`, `mouse`, `crayfish`, `zebrafish`, `zea`, `sor`, `sol`, `ara` or `rice`. The command checks the [reference files](../configs/genomes.csv), selects gene features and writes the 6 kb FASTA, coordinate table and input summary. Use exact `gene_id` values (including any version suffix) or `Name` for RefSeq crayfish. Use `--id-attribute ID` if your identifiers are taken from that GFF3 attribute. Missing or nonunique matches stop preparation. For a custom assembly, use the five-column table below.

Use a separate output directory for each input version. Keep sequences, embeddings and model inputs together by version. For the paper's 26 tasks, follow the [reference workflow](reproduction.md#task-plans) with its pinned inputs and scripts.

## 3. Normalize the tables

Use UTF-8, tab-separated text, a single header row, no repeated IDs and no whitespace inside identifiers. In the [example](../examples/new_species), G07 is an unlabeled neighbor, G06 is an isolated target and G03 has measured expression zero. All seven genes have sequence inputs. Six have targets.

| File | Header | Interpretation |
|---|---|---|
| [genes.tsv](../examples/new_species/genes.tsv) | `gene_id`, `chromosome`, `start_1based`, `end_1based`, `strand` | Row order determines FASTA and graph-node order. Use + or −, encoded as ASCII + or - |
| [labels.tsv](../examples/new_species/labels.tsv) | `gene_id`, then one or more output names, such as `leaf` and `root` | One finite, nonnegative target per named output. Names begin with a letter and contain only letters, digits or underscores |
| [ppi.tsv](../examples/new_species/ppi.tsv) | `gene_a`, `gene_b` | One unordered pair per row. The graph loader creates both directions |
| [tf.tsv](../examples/new_species/tf.tsv) | `tf_gene`, `target_gene` | Optional directed edges, regulator in the first column. A missing TF network requires a PPI-only model path |

**Expression.** The helper expects final expression labels. It never guesses units or transforms a column. Do not feed raw read counts into a TPM transformation. If following the dominant single-output experiment with replicate TPM values, compute the sample-wise log transform and then the mean. For values 0 and 8 TPM, the label is `(log2(1) + log2(9)) / 2 = 1.58496`. Taking the log of the mean gives 2.32193 and changes the target. Retain measured zeros. For a missing output, resolve missingness upstream or prepare a separate task. A zero placeholder will be interpreted as observed expression.

Other paper tasks have different definitions. In rice and in the developmental zebrafish dataset, the underlying group summaries use the median before the log transform. Zebrafish keeps stage or tissue outputs separate. Use the [archived source guide](preparation.md) for exact dataset definitions. Use the training partition alone to estimate any additional target standardization. Apply that same transformation to validation and test genes.

**Network.** Use an independent prior. In the paper's STRING workflow, filter on the combined score at 700 or higher on the 0–1,000 scale, map proteins to stable genes, collapse repeated pairs and remove self-edges. The threshold applies to STRING scores only. Treat TF regulation and functional associations as different relations. Resolve unmapped endpoints before preparing the files. Do not use the target expression matrix as a covariate or to construct the same-task prior.

## 4. Check and prepare

From the repository root, table validation needs only Python. FASTA preparation uses the pinned pyfaidx dependency. The example is synthetic and only tests the input contract. Use your own matching assembly and tables for preparation.

```sh
python -m seqnetexpr.new_species --input examples/new_species
python -m seqnetexpr.new_species --input ../my-species
python -m seqnetexpr.new_species --input ../my-species --genome ../assembly.fa --out ../prepared
```

Use a new output directory. Supply a plain or gzip-compressed genomic FASTA. Allow space for a temporary uncompressed copy when needed. The helper creates a temporary index and accepts A, C, G, T and N in the sampled sequence. Resolve other ambiguity codes explicitly before preparation. It checks all graph endpoints, target membership, duplicates, self-edges, strand, sequence length and partition size. It cannot determine whether the selected assembly, TPM units, gene mapping or biological prior are correct.

The [original chromosome splitter](../research/build_new_species_splits.py) assigns whole target chromosomes, aiming for 70%, 15% and 15% of chromosomes, using seeds 42, 456 and 1024. The helper sorts numeric chromosome names numerically and other names lexically before assigning reversible ranks. The summary records original chromosome names and the assignment at each seed. Each partition needs at least two targets. Gene counts need not follow the chromosome proportions. For too few chromosomes, define and report a different blocked design separately.

| Prepared file | How to use it |
|---|---|
| `all_annotated_genes_6kb.fa.gz` and `all_annotated_genes_6kb_metadata.tsv` | Both follow genes.tsv order. Each sequence is exactly 6,000 bases |
| `candidate_labels.tsv` | Targets only. Columns are gene ID, chromosome and the supplied output values under `log2_tpm_plus_1__<name>`. The prefix is a reader convention and no second transform is applied |
| `target_split_seed_<seed>.tsv` | One assignment per target. Share these files across models compared on the same task |
| `ppi.tsv` and optional `tf.tsv` | The original, validated edge tables |
| `input_summary.json` | Node, target, relation and isolated-target counts, output names, partition assignments and total N count including padding |

## 5. Connect the prepared inputs to the model

The helper ends at preparation. It does not add a species to the archived training registry, choose an architecture or generate a checkpoint. Create a separate adapter for the new task and output directory. Leave the archived reference identities and checksums unchanged.

| Component | Plant reference | Animal reference |
|---|---|---|
| Frozen encoder | [Rice AgroNT](../research/new_rice/extract_agro_embeddings.py) | [Zebrafish NT](../research/new_zebrafish/extract_nt_embeddings.py) |
| Read labels, partitions and edges | [load_target_data and load_graph](../research/new_rice/train_rice_hgnt.py) | [load_data and load_graph](../research/new_zebrafish/train_multistage.py) |
| Reference graph model | [Rice graph training](../research/new_rice/train_rice_plantcad2_graph.py) | [Fish graph training](../research/new_zebrafish/train_fish_backbone_graph.py) |

1. Point the adapter at your own FASTA, metadata, encoder location and output directory. The example encoder paths refer to their original species. Review the [encoder terms](weight_terms.md). Animal and plant choices follow this study's design.
2. Keep the encoder frozen. Follow the selected native tokenizer, length checks and pooling mask. The rice AgroNT path removes special tokens from pooling. The zebrafish NT path includes CLS under the attention mask. Confirm sequence coverage and inspect any truncation before comparing results.
3. Form the gene-to-row map from the saved feature IDs. Align labels and edges by gene ID. Require one feature vector for every graph node. Point the PPI and TF readers at the prepared filenames, using undirected mode only for PPI. Without a TF table, follow the [single-network crayfish architecture](../research/encoder_baselines/run_crayfish_single_ppi_graph_grid.py) or an explicitly defined single-relation adapter. Never copy PPI into a TF channel.
4. Set tissue names and output dimension to the actual labels. Adapt species-specific shape checks, fixed filenames and command choices. Keep all prior graph nodes visible for the transductive comparison. Compute the loss on training targets only. Use validation MSE for checkpoint selection and evaluate test targets after selection.
5. Before any training, compare node and gene counts, check one locus on each strand, confirm that no chromosome crosses partitions, and verify that every target maps to a feature row. Preserve the task metadata and the exact list of genes for each split.
