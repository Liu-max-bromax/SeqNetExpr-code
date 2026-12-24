# Coverage of the paper

This snapshot tracks the selected SeqNetExpr models. Code under [research](../research) includes 149 original AutoDL files, 16 additional original preparation files, and four extension programs (two with documented removals). The [source manifest](../configs/source_files.csv) records the SHA-256 of each file. The new dispatcher selects a historical entry point. The original program still defines the transformations, optimizer and model.

| Material | Included | Verification boundary |
|---|---|---|
| Prediction architecture and performance | [26 task settings](../configs/experiments.json), [78 chromosome partitions](../configs/splits.csv), [per-run records](../configs/reference_runs.csv) | Architecture and input checks, historical metrics and parser checks. No fresh GPU fit in this audit. |
| Encoder comparisons | [Pinned upstream files and original extractors](../docs/encoders.md) | The reference task commands use NT or AgroNT. The installer covers 72 upstream files from nine model families, including the Enformer baseline. Comparison extraction has its own interfaces. |
| Baselines | [212 task and method pairs](../configs/baselines.json) and [636 seed records](../configs/baseline_runs.csv) | All three metrics checked against the original results and paired table. Study test genes and labels independently matched for 252 records. Another 384 have per-seed summary evidence only. |
| Network comparisons and structure | [Table index](../configs/comparison_index.csv), [settings and original source hashes](../configs/comparison_runs.csv), [launch options](../configs/comparison_commands.json) | 770 matched controls including ten PPI aliases. The [S8 row map](../configs/manuscript_s8.csv) covers all 538 manuscript rows. Keep the Fig. 3 models, architecture grid and later PlantGFM follow-up distinct. |
| Supervised sequence features | [Table S7 source map](../configs/manuscript_s7.csv) and [original feature archive](../docs/comparisons.md#supervised-feature-comparison) | 16 configurations and 48 seed rows. The read-only check uses stored held-out predictions and the original scoring function. |
| Expression strata | [Original Table S10 statistics](../docs/comparisons.md#expression-strata-and-network-coverage) | Uses paired held-out predictions and network coverage from the 18 primary tasks. The historical processed input is in the project archive. |
| Figures 5–7, S7, S10 and S11 | [Gradient and neighbor code](../docs/interpretation.md), [panel index](../configs/interpretation_panels.csv) and [artwork digests](../configs/figures.json) | Selected model tracks, rankings and prediction values were compared with the archived analysis outputs and source tables. Complete rendering scripts are excluded. |

## How the training entries were identified

The reference path in each original paired-by-seed row was joined to the preserved result JSON. Each recorded file hash matched its source inventory. All 1,908 reference values in the paired comparisons also matched the archived paper table within 1e-9. These rows repeat the same 78 reference runs across baselines and metrics. They do not represent 1,908 independent SeqNetExpr fits.

The [run registry](../configs/reference_runs.csv) contains the task, seed, historic model and mode, best and final epoch, validation loss, test size, relative result path, result checksum and three metrics. The command arguments are reconstructed from the result paths, archived settings and original argument parsers. They select one task and seed per call. They are not a verbatim shell history. The checked settings are 300 maximum epochs, 15 patience, learning rate 0.0001, weight decay 0.001 and dropout 0.3. Other switches retain the original program behavior.

| Selected tasks | Original training entry relative to research/ | Head |
|---|---|---|
| Human A, mouse A and eight DeepCRE plant A tasks | `encoder_baselines/train_backbone_comparison.py` | GATv2, one layer |
| Human B | `journal_materials/human_hpa_trial/run_hpa_trial.py` | GATv2, one layer |
| Mouse B | `journal_materials/mouse_alt_expression/run_mouse_alt_trial.py` | GATv2, one layer |
| Crayfish A and B | `encoder_baselines/run_crayfish_single_ppi_graph_grid.py` | GCN, two layers, PPI only |
| Zebrafish A and B | `new_zebrafish/train_fish_backbone_graph.py` | GCN, two layers, 18 or 8 outputs |
| Eight external expression plant B tasks | `encoder_baselines/run_agront_plant_graph_grid.py` | Maize and sorghum use GATv2 × 2, tomato uses GCN × 2 and Arabidopsis uses GCN × 1 |
| Rice leaf and root A | `new_rice/train_rice_plantcad2_graph.py` | GCN, two layers, `--backbone reference` for AgroNT |

## Verification completed on the private archive

* `python paper/check_tables.py` checks the 18 primary and 8 supplementary tasks, split counts and disjoint chromosome membership per seed. `python -m paper.check_entrypoints` checks the historical argument parsers or imports the argument-free mouse extractor. It intercepts parsing before data loading or fitting. The parser registry also covers the newly integrated sequence preparation commands. Batch drivers that start work on import are excluded.
* All 78 prepared inputs passed count and dimensional checks with the archived extension assembly code. [Input checks](../configs/input_check.csv) distinguish raw trial inputs from saved label manifests. Human B and mouse B labels reconstructed from the three restored raw inputs matched the preserved manifests for all three seeds each. Maximum absolute label difference was zero. The 72 prior holdout digests and six additional crayfish digests from original predictions match all 78 test sets. The six new comparisons used one study predictor and eight baselines per partition. Crayfish A and B are separate. The [400-individual label builder](../seqnetexpr/crayfish_a.py) is retained separately.
* The analysis audit checks the reported profiles and local tracks, the original 103 human and maize edges, and 182 SF2 and 52 cpb neighbor ranks. The exact crayfish predictions come from the dedicated replay record. The two interpretation methods and their supporting files are documented separately from the main training and benchmark tasks.
* [Cache verification](../docs/cache_replay.md) includes the original Enformer arrays, pinned upstream parameters, one-hot checks and the 24 archived control groups. A clean preflight is a dependency check only.
* A separate private GitHub checkout restored 184 files, including 19 prepared network files. Git LFS supplied the five original source archives and mapping files. The full weight inventory was installed and verified in a separate Linux workspace from the authorized ZIP. The provider routes and representative independent downloads were also checked. See the [README checkout commands](../README.md#quick-start) and [offline preflight](../docs/reproduction.md#verification-scope).
* Exact retraining, numerical equality of newly extracted features, fresh baseline and ablation runs, automated raw-dataset preparation and release clearance remain open. Public-facing packages must exclude fitted model files, private data and local credentials.
