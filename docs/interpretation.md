# Gradient and neighbor importance

The two interpretation methods here are gradient attribution and network-neighbor importance. The [panel register](../configs/interpretation_panels.csv) links figure components to the algorithms and archived output identities. Per-gene prediction tables and analysis recipe inputs are supplied separately when authorized.

## Find and verify one result

```sh
python -m seqnetexpr.interpretation
python -m seqnetexpr.interpretation --panel 5c
python -m seqnetexpr.interpretation --panel 7h
```

The following optional checks require the original private archive. Each reads files without running a model. Use the actual root containing `all/` and `operations/`. `--table` identifies a preserved plotting or replay table by its bytes, even after renaming. Use `paper.check_figures` on an SVG, including its unselected layers, to verify that it is the intended version.

```sh
python -m seqnetexpr.interpretation --originals ../private-archive
python -m seqnetexpr.interpretation --inputs ../private-archive
python -m seqnetexpr.interpretation --results ../private-archive
python -m seqnetexpr.interpretation --table ../private-tables/H1_smoothed_gradient.csv
python -m paper.check_figures 5 ../private-artwork/Figure5_Sequence.svg
```

[Source inventory](../configs/interpretation.csv) records the SHA-256 of each complete original, the retained line ranges, any literal edits to dispatch or imports, and the packaged hash. A line range is one-based and inclusive. `--originals` checks 22 lab files and replays the selection byte for byte. The remaining source, `exactcode.py`, was executed from the workstation with the crayfish edge directory on the Python path. The package places that unchanged file next to `full_edges.py`. The archive check does not execute these scripts.

## Gradient results

| Panel | Included measurement | Source data and checks |
|---|---|---|
| 5a | Human mean profile | 19,042 scored genes out of 19,227 eligible. The displayed smoothed maxima occur at TSS −1,025 and TTS −44 bp. |
| 5b | SNF8 model track | Human seed 1102. The 2,000 displayed positions have a maximum at TSS −22 bp. |
| 5c | Zm00001eb105120 model track | Maize leaf seed 42. The 2,000 displayed positions have a maximum at TSS +50 bp. |
| 5f | HBG1 gradient letter heights | Human seed 1024. The displayed 21 bases center on chr11 position 5,249,894. All 274 promoter gradient values were checked. |
| 5h | Zm00001eb333100 upper track | Maize leaf seed 456. The acceptor A at chr8 position 3,889,127 is input index 3274, counting from zero. The 400 values run from −200 through +199 bp. |
| 7a | Crayfish mean profile | 36,736 scored genes. Among 36,167 original targets, 35,863 were scored. Among 892 additional annotated genes, 873 were scored. Only the original target set has held-out evaluation status. |
| S7 | Maize leaf mean profile | 39,334 scored genes out of 39,756 eligible. The experiment handoff used file prefix S1. |
| S10 | Zm00001eb333100 gradient track | The two 3 kb windows share the same score file as 5h. The intervening genomic gap was not scored. The handoff used file prefix S4. |

The [original gradient function](../interpretation/operations/gene_importance_20261128/attribution.py) and [single-pass implementation](../interpretation/operations/coding_oof_20261207/single_pass.py) calculate a first-order estimate for a change in the input token embedding. With model parameters frozen, the code records the derivative of the target prediction with respect to the six-base token embedding. It takes the dot product with the alternative embedding minus the reference embedding. This is distinct from running the full model for every substituted sequence. The two programs preserve their native tokenization, pooling, precision and coverage checks. The earlier maize map in 5h and S10 was reused by the study after the original consistency checks. The retained calculation is `gradient_map`.

**Execution path for 5h and S10.** The original maize run used the CPU implementation with seed 456. The later cross-fold directory reuses this array. Running the same head on CUDA can change the values. For an isolated replay with the matching private head, start from the staged analysis root after checking the model pairs. Use the original external maize leaf labels and the original 6 kb sequence. The following example only reads inputs.

```sh
PLANT_EXPRESSION_SOURCE=external CUDA_VISIBLE_DEVICES="" python -B - <<'PY'
import sys
from pathlib import Path
import torch
sys.path.insert(0, "operations/gene_importance_20261128")
from attribution import (UnifiedModelAdapter, FrozenSequenceEncoder,
                         encoder_config, load_sequences, gradient_map)
torch.set_num_threads(6)
torch.set_num_interop_threads(1)
gene = "Zm00001eb333100"
folder = Path("operations/coding_oof_20261207/models").resolve()
model = UnifiedModelAdapter("zea", 456, folder, "cpu").load()
model.model.requires_grad_(False)
assert model.gene_index[gene] in model.test_indices
encoder = FrozenSequenceEncoder(encoder_config("zea"), model.device, 1)
encoder.model.requires_grad_(False)
sequence = load_sequences("zea", [gene])[gene]
assert len(sequence) == 6000
values, qc = gradient_map(model, encoder, gene, sequence)
print(qc)
assert values is not None and values.shape == (6000, 4)
PY
```

For 5b and 5c the archived records specify CUDA and `gradient_map`. For 5f the stored human example matches the CPU single-pass calculation. Use the QC record attached to each individual map when comparing devices.

The `first_order_delta` array has 6,000 rows and four columns in A, C, G, T order. The reference change is zero. The position score sums the absolute values across the four columns and divides by three. Only fully finite rows contribute to the position mean. Cosine similarity below 0.999 or absolute prediction drift above 0.01 fails the reconstruction check. Missing scores remain missing. The human and crayfish profiles have six unscored positions each.

[Human and maize aggregation](../interpretation/operations/coding_oof_20261207/postprocess.py) uses input indices 0–2999 and 3000–5999. The reference offsets run from −2000 to +999 and −1000 to +1999. Smooth each end separately using a Gaussian with σ = 8 positions and reflection at the ends of the finite range. [Crayfish aggregation](../interpretation/operations/crayfish_reaudit_20261209/annotation_gradients.py) combines both tiers. Figure 7a uses a separate centered 51-base moving mean per end with at least 26 observations. Reapply the nonzero coverage mask.

**Coordinate detail for 5c.** The positive-strand maize extractor uses the one-based annotated start directly in a zero-based FASTA slice. In this local genomic track the input index is the TSS offset plus 1,999. The peak at +50 therefore uses index 2049. The human negative-strand SNF8 track uses offset plus 2,000. The across-gene plots use the archived input-axis convention. These rules were checked against the displayed arrays and should not be interchanged.

## Neighbor results

| Panel | Target and model | Interpretation |
|---|---|---|
| 6a | SC5D, human seed 1024 | 35 edges to 34 distinct neighbors. SREBF2 occurs in two relation types. |
| 6b | SC5D | Delete the MYC and SREBF2 regulatory edges separately. |
| 6g | AY109829, maize leaf seed 1116 | 68 edges to 68 neighbors of Zm00001eb433650. |
| 6h | AY109829 | Delete the regulatory edge from KN1. |
| 7g | SF2, crayfish A fold 03 | Rank the 182 direct PPI neighbors. |
| 7h | SF2 | Recompute predictions after separately removing Hrb27C and Dim1. |
| S11a | cpb, crayfish A fold 04 | Rank 52 direct PPI neighbors. |
| S11b | cpb | Recompute predictions after separately removing twf and Arp1. |

[Edges.emit](../interpretation/operations/coding_oof_20261207/edge_effects.py) compares a single removal to the intact prediction on the same model and device. Importance is the absolute prediction change. Signed change is the prediction after removal minus the intact prediction. Absolute error is measured against the observed expression. A large change need not increase the error. PPI deletion removes both directions, whereas a regulatory deletion removes only the directed edge into the target. The 103 human and maize edge entries were matched to the study table now numbered S13.

[Crayfish scoring](../interpretation/operations/crayfish_coexpression_20261212/full_edges.py) ranks the rapid single-edge calculations within each target. It uses the 36,167 original targets. The 892 additional sequence targets do not enter this step. [Exact replay](../interpretation/operations/crayfish_coexpression_20261212/exactcode.py) recomputes intact and edited predictions by a full forward pass. For 7h and S11b, `result` in the register points to the ranking file, `workstation_source` identifies the exact replay, and `table` identifies the handoff values used for plotting. Do not substitute the earlier stored test prediction for the intact replay.

## Scoped preparation

For the paired human and maize analysis, follow the [reproduction guide](reproduction.md#gradients-and-neighbor-importance). Use `human_a` and `zea_leaf_b` to prepare the matching labels and feature inputs. The analysis trainer itself selects external maize leaf labels. These task keys do not select the performance-table head. The original paired reader opens both coding tables. Keep them together.

```sh
python -m seqnetexpr.assets genome --root ../pair-analysis/all --species human --resume
python -m seqnetexpr.assets genome --root ../pair-analysis/all --species zea --resume
python -m seqnetexpr.assets weights --root ../pair-analysis/all --encoder main
python -m seqnetexpr.assets preflight --root ../pair-analysis/all --task human_a
python -m seqnetexpr.assets preflight --root ../pair-analysis/all --task zea_leaf_b
python -m seqnetexpr.folds --scope human-maize
```

The last command prints the two native training calls. Before running either, complete [Step 1](reproduction.md#step-1-extract-the-frozen-features) for each corresponding task with `--root ../pair-analysis/all`. Run native training from the analysis parent after reviewing the printed commands. Skip the performance-table training step for this workflow.

The scoped stage retains 972 human and 972 maize rows of the historical window table in original order. It drops the 393 crayfish records and checks the bytes of the filtered table. An authorized prefiltered copy can instead be supplied to `folds --scope human-maize --init` with `--windows PATH`. The original private source and its hashes stay intact. The full historical artifact checks require the complete original archive, including its own paths and file identities.

The separate crayfish preparation uses `python -m seqnetexpr.folds --scope crayfish --init ../cray-analysis --recipe-source ../authorized-recipes`, followed by input restoration with `--root ../cray-analysis/all --task crayfish_a --source ../authorized-inputs`. Install NT and prepare both original sequence caches for that task. Recreate quality checks for the new model before running dependent workers.

## Private replay layout

For a source-only review, use `python -m seqnetexpr.interpretation --init ../trace`. To include the complete native trainer and split inputs, use the two commands below instead. They print the original fit commands without launching them. The [recipe manifest](../configs/analysis_recipes.json) distinguishes original sources, a relocated training excerpt with an explicit fit switch, fixed inputs and historical QC. Historical QC files are excluded from the staged run. Recreate QC from the new models before launching dependent workers.

```sh
python -m seqnetexpr.folds --init ../private-analysis --recipe-source ../authorized-recipes
python -m seqnetexpr.assets restore --root ../private-analysis/all --source ../authorized-inputs
```

Use Linux and prepare the [model inputs](inputs.md), frozen encoders and features in the staged `all/` tree. Consult the [analysis input register](../configs/interpretation_inputs.csv) for the 23 checkpoint identities, manifests and QC records. Fitted checkpoints are excluded. These GCN2/QV analysis models have six human, ten maize and seven crayfish assignments. The four complementary crayfish partitions have their own split manifests even when their numeric seed is 42. Do not substitute performance-table models for them.

## Historical model and feature check

For an authorized archive, first check all of the original input records with `python -m seqnetexpr.interpretation --inputs ../archive`. Before reusing archived heads, check the isolated replay tree separately.

```sh
python -m seqnetexpr.interpretation --model-pairs ../private-analysis
```

This command reads the original 23 head files, saved test predictions, complementary split files and the five ordered feature matrices used by the human, maize and crayfish models. It compares the underlying matrix values to the archived tensor digests. A dimensional or gene-order match alone cannot establish that an old head receives its original inputs. If a digest differs, keep the two trees separate. A new experiment must use its own matched model, features and quality checks. None of these verification commands generates a trained model or calls a worker.

## Original analysis entry points

The following describes the original entry points for an authorized, isolated replay. The verification commands above never start these jobs. Archived programs write files beside their sources, may resume existing results or wait for prerequisites, and assume trusted inputs. Never run them in the source archive. Use the host scheduler and project GPU admission rules before any GPU work.

| Directory under operations | Original steps |
|---|---|
| `coding_oof_20261207` | For gradients use `sequence_queue.py SPECIES DEVICE WORKER_ID` followed by `postprocess.py SPECIES position`. Species is `human` or `zea`. The historical fold table, pilot QC files and CPU single-pass records are prerequisites. For neighbors use `analyze_folds.py edges DEVICE 0 1` then `analyze_folds.py supp_edges DEVICE 0 1` and `postprocess.py SPECIES network`. The historical window list sets processing order. |
| `crayfish_reaudit_20261209` | Use `maps.py DEVICE` for the original targets, then `downstream.py` to validate completion. The retained completion check stops on missing records. Restore the annotation inputs or prepare them with `annotation_gradients.py prepare` using the matching RefSeq reference and pysam. Follow with `annotation_gradients.py DEVICE` and `annotation_gradients.py summarize`. Both completion markers must be present before aggregation. |
| `crayfish_coexpression_20261212` | `full_edges.py cpu` produces the fold-specific edge lists. `exactcode.py` writes the full forward-pass results to standard output. It runs on import. |

Device arguments for the native workers are `cpu` and `cuda`, subject to the preserved precision and QC requirements. The restricted snapshot stages the analysis trainer separately and omits optional cross-analysis comparisons, job supervisors and complete figure rendering scripts. The general feature extraction, benchmark and ablation code remains separate.
