<h1 align="center">SeqNetExpr</h1>

<p align="center"><strong>Gene expression prediction from DNA sequence and biological networks</strong></p>

<p align="center">
  <a href="docs/reproduction.md">Reproduction</a> &nbsp;·&nbsp;
  <a href="configs/tasks.csv">Study tasks</a> &nbsp;·&nbsp;
  <a href="docs/new_species.md">New species</a> &nbsp;·&nbsp;
  <a href="docs/interpretation.md">Interpretability</a>
</p>

SeqNetExpr predicts gene expression by combining DNA sequence features with gene network information. A frozen genomic foundation model encodes two 3 kb DNA segments flanking the transcription start and termination sites of each gene. Graph models aggregate features from neighbors in protein association and transcription factor–target networks, depending on which networks are available for the task.

The study evaluates **26 tasks across nine species** (18 primary and eight supplementary) using chromosome-based splits. [Task definitions](configs/tasks.csv) · [Results and verification](paper/README.md)

[![SeqNetExpr framework showing the study species, DNA windows, graph encoding, feature fusion, and expression prediction](docs/figures/seqnetexpr.png)](docs/figures/seqnetexpr.png)

*Figure 1. Overview of the SeqNetExpr workflow. The scatter plot illustrates prediction output using simulated data.* [Full-resolution figure](docs/figures/seqnetexpr.png)

## Quick start

Clone the public code release and run the offline checks with Python 3.12.

```bash
git clone https://github.com/Liu-max-bromax/SeqNetExpr-code.git
cd SeqNetExpr-code
python paper/check_tables.py
python -m seqnetexpr.comparisons check
python -m seqnetexpr.new_species --input examples/new_species
python -m seqnetexpr.plan --root ../study --task rice_leaf_a
```

The synthetic input check and workflow preview run without study data, model downloads or a GPU. The plan prints commands for inspection.

## Reproduce the study

Set up the [Linux environment](docs/reproduction.md#prepare-an-isolated-linux-environment) and supply the reference files described in the [data access guide](docs/data_access.md). The [rice example](docs/reproduction.md#rice-leaf-example) shows how to check the inputs before the two model stages.

1. **Extract frozen sequence features.** Download the study version of the [pretrained encoder](docs/encoders.md) and [compute gene embeddings](docs/reproduction.md#step-1-extract-the-frozen-features).
2. **Train and evaluate the expression model.** [Fit the graph model](docs/reproduction.md#step-2-train-the-selected-model) and evaluate it on held-out chromosomes. The [reference runs](configs/reference_runs.csv) provide the recorded metrics for comparison.

The [baseline and ablation guide](docs/comparisons.md), [interpretability guide](docs/interpretation.md), and [figure-to-code index](configs/interpretation_panels.csv) cover the corresponding analyses. Use the [input audit](docs/reproduction.md#verification-scope) to check the checkout before running experiments.

## Experiment code

| Experiment | What the repository contains | Entry point |
|---|---|---|
| Sequence feature extraction | Strand-aware 6 kb input preparation, a downloader for pinned upstream models, and the original extractors for the reference and alternative encoders. | [Encoder guide](docs/encoders.md) and [feature extraction](docs/reproduction.md#step-1-extract-the-frozen-features) |
| Expression prediction | Original training and evaluation code for 26 tasks across nine species, with three recorded chromosome splits per task. | [Task registry](configs/tasks.csv) and [training guide](docs/reproduction.md#step-2-train-the-selected-model) |
| Baseline comparisons | Random Forest, LightGBM, XGBoost, SVM, Ridge, deepCRE, DeepCBA, Basenji2 and Enformer implementations, with the applicable task and seed settings. | [Baseline guide](docs/comparisons.md#baselines) and [run index](configs/baseline_runs.csv) |
| Network ablations and architecture | Sequence-only, no-edge, randomized, PPI-only, TF-only and real-network controls where applicable. Includes the graph operator, depth and fusion comparisons and the completed crayfish grids. | [Network guide](docs/comparisons.md#network-and-architecture-experiments) and [comparison index](configs/comparison_index.csv) |
| Supervised sequence features | Table S7 deepCRE and Enformer controls for human and mouse A. Includes the run settings, seed-level summary and a reader for verifying a separately supplied historical archive. | [Table S7 guide](docs/comparisons.md#supervised-feature-comparison) and [48 seed records](configs/manuscript_s7.csv) |
| Expression strata and network coverage | Original statistics for expression strata and the network coverage comparisons, with the required paired prediction format. | [Tables S9–S10 guide](docs/comparisons.md#expression-strata-and-network-coverage) |
| Interpretability | Original base-level gradient and network-neighbor importance calculations for the selected manuscript panels. | [Interpretability guide](docs/interpretation.md) and [panel index](configs/interpretation_panels.csv) |

## Data and model access

The public release provides code, task definitions, chromosome assignments, result summaries and file fingerprints. Obtain reference genomes, expression inputs and network resources through the [data access guide](docs/data_access.md). Full study replay can require separately authorized group inputs, processed network files or historical caches. The synthetic example is included for a self-contained input check.

The [pretrained encoders](docs/encoders.md) are available from their original providers under their [respective terms](docs/weight_terms.md). Use the training workflow to obtain expression prediction checkpoints.

## Contact

For questions about SeqNetExpr, reproduction, data access, or citation, email [2419893526@qq.com](mailto:2419893526@qq.com).
