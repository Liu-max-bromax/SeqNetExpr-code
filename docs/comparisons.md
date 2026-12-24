# Baselines and ablations

This release maps paper rows to the original implementations. Model classes, feature pooling, label transforms, splits, early stopping and metrics remain in the research files. The new module checks tables, stages files and prints commands. It has no execution switch.

## Find a comparison

The examples below use a full private directory. For a single task, use [the task plan](reproduction.md#task-plans). The scoped `comparisons inputs --task TASK` checks the relevant historical overlays where present. Other species use the selected prepared input manifest. The separate `assets verify` step checks every selected file.

Start in the repository root with Python 3.11 or newer. Use Linux for the historical programs. Install the [research dependencies](../requirements-research.txt) and the appropriate [additional packages](../requirements-comparisons.txt) for the specific experiment. The check and preview commands only use the Python standard library.

```sh
python -m seqnetexpr.comparisons check
python -m seqnetexpr.comparisons init --root ../comparison-run
python -m seqnetexpr.assets restore --root ../comparison-run/all --source ../authorized-inputs
python -m seqnetexpr.comparisons baseline --root ../comparison-run --task zea_leaf_a --method svm
python -m seqnetexpr.comparisons graph --root ../comparison-run --scope network --task human_a --backbone NT --condition graph_no_edges
```

`init` requires a new directory outside this repository. It creates `all/` with the original layout and `operations/` with the supplementary batches. Use `../comparison-run/all` as the root for [inputs](inputs.md), feature preparation and reference training. The restore command includes the 24 input manifests and sources checked below. Frozen embeddings, fitted checkpoints and some method-specific intermediate caches must be prepared separately.

The commands reconstruct the relevant flags from result metadata, study tables and native parsers. They are not a shell transcript. Native programs can train multiple seeds, species, tissues or conditions per call. Review each note, use isolated output directories and execute a shared batch only once. Never import `fill.py` to inspect it. Its module body starts the historical job. The original shell files are provenance records with historical environment and output assumptions.

## Baselines

[Table S2](../configs/table_s2.csv) contains the original rounded means and sample standard deviations for 26 reference and 212 baseline entries. [Baseline records](../configs/baseline_runs.csv) identify each seed, source path, checksum, paired comparison input and audit status. Look up `task/method` in [the native command registry](../configs/baselines.json). The original paired comparison code is [build_all_model_significance.py](../research/journal_materials/build_all_model_significance.py).

| Historical family | Tasks | Where to start |
|---|---:|---|
| RF, LightGBM, XGBoost, SVM and Ridge | 26 each | Use the species-specific table, preprocessing and feature ordering. |
| DeepCRE and DeepCBA | 26 each | Crayfish DeepCBA uses its dedicated STRING PPI implementation. |
| Basenji2 | 26 | The original program names include `basenji2` and `plantcre_basenji2`. Preserve the recorded method identifier and output path. |
| Enformer | 4 | Human and mouse A and B only. Restore the CAGE feature cache and the B target manifests. |

For the four non-rice plant species, cohort A uses the original expression labels with RBF SVM. Cohort B uses external labels with linear SVM. Tomato and Arabidopsis require the corrected complete feature directory. The ML previews isolate the output destination to avoid replacing a combined table. DeepCRE, PlantCRE and DeepCBA share one invocation per tissue across those four species, with augmentation disabled. Historical order matters for batched jobs.

For human and mouse use the [two-stage Enformer procedure](cache_replay.md#enformer-for-human-and-mouse). A fresh run calls the original [sequence preparation](../research/new_human_mouse/prepare_enformer_sequences.py) and [cached extraction](../research/new_human_mouse/extract_enformer_features_from_cache.py). A separate reference route restores the two historical matrices. All four task variants use the supplied splits and the corresponding A or B labels. Keep both B target manifests. See [the raw label check](../paper/check_alternative_labels.py).

The audit links 636 task, method and seed records to 404 result files, including shared tables. For 252 records the study audit matched test genes and labels. For the other 384, covering the four non-rice plant species, the surviving baseline evidence consists of per-seed metrics. Do not infer per-gene agreement from the aggregate results. The CSV preserves both paths when the paired table used a corrected summary.

### Baseline input dependencies

Several native readers use files under earlier result directories. The restore command supplies the [21 original target and split manifests](../configs/baseline_inputs.csv) and [three alternative expression inputs](../configs/restored_inputs.csv) at their recorded relative paths. Use `python -m seqnetexpr.comparisons inputs --root ../comparison-run` for a read-only byte check of these 24 files. For sequence and ML inputs follow the [cache recipes](cache_replay.md#baseline-inputs).

* Human and mouse A use `new_human_mouse/Results_NT_Frozen_MLP_ProteinCoding_ThreeSeed_ChrSplit` and `Results_HGNT_TwoGraph_FullGraph_ThreeSeed_ChrSplit`. The [historical producer](../research/new_human_mouse/train_NT_frozen_MLP_three_seed.py) trained an earlier model. Restore the files directly for the baselines. [Prepare the baseline features](../research/new_human_mouse/prepare_updated_baseline_inputs.py) and [paired DeepCBA sequences](../research/new_human_mouse/prepare_updated_deepcba.py) under `UpdatedBaselines/inputs`. The mouse sequence models additionally read `precomputed_sequences/mouse_sequences.pt`. Human and mouse B use the two alternative Enformer manifests.
* Crayfish A and B use the original RefSeq targets. The [B label builder](../research/journal_materials/crayfish_b/build_labels.py) checks the three original A split files. The B data source is restricted. Keep the original A/B label files separate. The paired DeepCBA program reads precomputed top STRING neighbor sequences.
* Zebrafish B uses [eight-tissue Bgee labels](../research/journal_materials/zebrafish_bgee_trial/prepare_labels.py). For rice and zebrafish ML features restore `prepared/ml_features.tsv` or use the respective [rice](../research/new_rice/build_rice_ml_features.py) and [fish](../research/new_zebrafish/build_fish_ml_features.py) preparation programs. Deep sequence programs have separate one-hot caches.
* The other plant species use `new_plant/generated_features/` or [complete corrected features](../research/journal_materials/build_complete_plant_ml_features.py) and the precomputed sequences named in each command.

## Network and architecture experiments

Use [the table index](../configs/comparison_index.csv) to choose a scope first. Join `series` to [the individual runs](../configs/comparison_runs.csv) and `launch` to [the command registry](../configs/comparison_commands.json). Substitute the same seed into every `{seed}` token. The `settings` column records fields available from that result. Blank architecture fields indicate the table did not specify a separate architecture key. Check the series and settings before comparing rows.

| Scope | Rows | Meaning |
|---|---:|---|
| `fig3` | 280 | Main comparison for 18 primary tasks. The displayed conditions vary by task. |
| `network` | 770 | 26 tasks × five assigned encoders with matched network controls. Includes the later completion batch. |
| `architecture` | 591 | Recorded architecture comparisons, including the original crayfish grids and the later S8 completion batch. Keep the recorded feature and cohort choices. |
| `extensions` | 316 | Selected supplementary comparisons for PlantGFM and Caduceus-Ph. |
| `plantgfm_followup` | 126 | Later coverage check of 18 plant tasks × seven graph heads. Of 378 seed runs, 198 were reused and 180 came from the completion batch. |

Several scopes reuse trained results. The union of the five indices contains 1,353 three-seed series, or 4,059 distinct result paths. The checks compare the three seed means and sample standard deviations to the unrounded or partially rounded exports with absolute tolerance 0.000002.

The compact Caduceus-Ph grid for crayfish B contains eight evaluated heads. The default single-layer GATv2 head is shared with the main comparison. The seven additional heads come from the original three-seed runs and use the native `--architectures` scope. Their command writes to a dedicated directory. The later `--paper-supplement` matrix lists the default B head and the full A grid.

[Table S8 row mapping](../configs/manuscript_s8.csv) links all 538 manuscript rows to archived result series. The completed crayfish grid contains 90 configurations for each cohort and 540 seed-level results in total. It reuses 153 earlier results and adds 387 runs from the [original completion-plan manifest](../comparisons/operations/S8_crayfish_grid_20261224/grid.json). The [portable runner](../comparisons/operations/S8_crayfish_grid_20261224/run_grid.py) calls the original model and trainer with those recorded settings. To validate a completion-batch configuration without fitting, preview its command and replace `--run` with `--check-only`. The compact and full-grid batches use the same cohort labels and STRING prior.

`sequence_only` omits the graph branch. `graph_no_edges` retains that branch with no edges. `randomized_graph` uses the original graph randomization. `ppi_only` and `tf_only` restrict the relations. `real_graph` uses the study network for that comparison. The 130 task and encoder pairs have 120 TF-only rows. Crayfish has no TF relation, so its ten PPI-only entries point to the same results as the ten real-graph entries. The network table uses 760 distinct series.

The selected main model can differ from the matched ablation model. For example, PlantCAD2 on maize and sorghum B used PPI only in the main comparison, while the matched full-network controls used both relations. The Caduceus-Ph head for crayfish A also differs across scopes. Use the exact table link. The older `train_network_ablation.py` and `train_structure_ablation.py` programs are retained separately from the rows mapped to the final network table.

## Source and cache integrity

* [Source hashes](../configs/source_files.csv) include the archived programs and two documented encoder subsets. [Companion hashes](../configs/comparison_files.csv) record the original and packaged files. The manifest labels the two project-root relocations and the portable S8 runner. Entries marked `exact` retain their original bytes.
* The historical [control batch](../comparisons/operations/backbone_controls_20261210/train_missing.py) uses 549 pending entries. For newly generated features run the [window checks and control staging](cache_replay.md#frozen-windows-and-matched-network-controls). A separate adapter rechecks the local hashes at startup. For historical archives only, use `python -m seqnetexpr.comparisons cache --root ../comparison-run --model dnabert2 --species human` to compare full files with the [preserved checksums](../configs/control_cache_sha256.json). The historical transfer route remains separate from the local one.
* The extension dispatcher stages the correct nested feature path. Produce the 18 PlantGFM supplementary task results first. The follow-up consumes those protocol, split and run files. [Details](cache_replay.md#plantgfm-and-caduceus-ph).

All scores in this snapshot are historical. Parser checks, formula checks, cache inventory records and source comparisons are separate from training a new model.

## Expression strata and network coverage

For Table S9, compare real-graph and sequence-only predictions on the same test genes within each coverage group. The group statistics require paired gene-level predictions and the real-graph coverage for that task and seed. They cannot be derived by subtracting full-test metrics. The [original extension report](../research/encoder_baselines/seqnetexpr_extension/report.py) shows the grouping and produces the seed-level extension outputs.

The archived [Table S10 analysis](../comparisons/operations/expression_strata_archive/analyse.py) uses paired held-out predictions from the 18 primary tasks. It computes the statistics at the 5%, 10% and 20% expression thresholds. The script checks 108 study metrics against the [original reference values](../comparisons/operations/expression_strata_archive/reference_metrics.json).

After `comparisons init`, place an authorized copy of `matched.tsv.gz` in `operations/expression_strata_archive/` within the staged workspace. The historical input contains 465,382 records. Its SHA-256 is `80baf4e643b1f5f40eca3d48c7666ca06455a786b92b9a22d07c7ee54b159e3b`. If generating the input from saved runs, pair the [reference and sequence-only predictions](#network-and-architecture-experiments) by task, seed, output condition and gene. Use each task's held-out expression label and whether the target receives at least one direct edge in the corresponding real network. Exclude self-loops. The tab-separated columns are `task`, `seed`, `condition`, `gene`, `observed`, `seq`, `graph` and `covered` (0 or 1). Keep the 18 zebrafish A stages and eight zebrafish B tissues as separate output conditions.

```sh
python ../comparison-run/operations/expression_strata_archive/analyse.py
```

The script writes the summaries beside the input and uses NumPy, pandas and SciPy. The historical paired prediction table is held in the project archive. The workbook rows were separately verified against the original summary exports.

## Supervised feature comparison

Table S7 (Table S9 in the original analysis handoff) evaluates human and mouse dataset A. For each feature source, use its matched feature-only, randomized-graph and real-graph results. The fourth row per species and feature source contains the original Figure 2 control. Enformer's feature-only row reuses the Figure 2 predictions. The deepCRE paired feature-only row comes from the dedicated downstream model, and the Figure 2 row retains the original sequence predictor.

The [seed index](../configs/manuscript_s7.csv) identifies all 16 configurations and three seeds for each, with held-out sizes, best epochs, metrics and original result file names. The separately authorized S7 archive contains the split-specific deepCRE features, Enformer graph-context features and saved predictions. Supply the historical Enformer target matrices from the [reference cache](cache_replay.md#enformer-for-human-and-mouse) as assembled files. Both feature sets use the original human and mouse A chromosome manifests. The [archive inventory](../configs/supervised_features.json) records file sizes and SHA-256 digests.

From the repository root, run the following in the research environment. The first command recomputes the 48 saved prediction rows using the original score function, checks the held-out genes and matches each row to the manuscript. It requires NumPy. The remaining commands prepare a separate Linux run directory and install the cached features.

```sh
python -m seqnetexpr.supervised_features check --archive ../authorized/table_s7_archive.zip
python -m seqnetexpr.comparisons init --root ../s7-run
python -m seqnetexpr.assets restore --root ../s7-run/all --task human_a mouse_a --comparisons --source ../authorized-inputs
python -m seqnetexpr.comparisons inputs --root ../s7-run --task human_a mouse_a
python -m seqnetexpr.supervised_features install --root ../s7-run --archive ../authorized/table_s7_archive.zip
python -m seqnetexpr.enformer reference --root ../s7-run/all
```

Only for a new fit, use the original programs below from within `../s7-run/all` after preparing the comparison environment. The cached deepCRE inputs are the original pre-output-layer activations. The [original comparison](../comparisons/operations/supervised_features_20261213/compare.py) fits the three paired heads on CPU with AdamW, learning rate 0.001, weight decay 0.0001, batch size 1024, up to 80 epochs and early-stopping patience 10. It averages incoming neighbors separately for PPI and TF and uses the archived seed-dependent relabeling for the randomized graph. The original [feature export](../comparisons/operations/supervised_features_20261213/check.py) is retained as provenance and has a feature-extraction entry point. Use the external archive to install the historical activations.

The original Enformer graph program initializes the node list and graph using the human and mouse reference NT paths. Prepare those two reference inputs in the same workspace with the [main feature extraction procedure](reproduction.md#step-1-extract-the-frozen-features) for `human_a` and `mouse_a`, including the [genome and annotation inputs](reproduction.md#rice-leaf-example). The Enformer predictor itself uses the installed CAGE matrices.

```sh
python ../operations/supervised_features_20261213/compare.py
python encoder_baselines/run_enformer_original_minibatch_graph.py \
  --species human mouse --seeds 42 456 1024 --modes randomized_graph hgnt \
  --variant gatv2_qv --epochs 100 --batch_size 256 --learning_rate 0.001 \
  --weight_decay 0.0001 --dropout 0.1 --patience 15 \
  --output_dir ../s7-enformer-graph
```

For Enformer's feature-only and Figure 2 rows, use the original mini-batch Enformer MLP baseline from `comparisons baseline` for `human_a` and `mouse_a`. For the deepCRE Figure 2 rows, use the standard `deepcre` baseline and its [one-hot inputs](cache_replay.md#baseline-inputs). The archived test predictions for these controls can also be verified directly with the S7 check. The archive contains feature values and results. Author-trained checkpoint files are acquired by fitting the corresponding models.
