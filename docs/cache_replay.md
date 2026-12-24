# Reproducing the caches in a clean checkout

Work from the repository root on Linux. Install the core requirements in the [installation guide](reproduction.md#prepare-an-isolated-linux-environment). The term **parent** below means a new directory such as `../study`. It contains `all/` for native code and data, and `operations/` for supplementary batches. Most commands use `../study/all`. The plan, comparison and windows commands take `../study`.

## Print a task checklist

```sh
python -m seqnetexpr.plan --task human_a --root ../study --comparisons
python -m seqnetexpr.plan --task all --root ../study --comparisons --resume
```

Both commands only print instructions. Use one checklist per clean workspace. Do not paste the entire list into a shell. Review disk space, model access and runtimes first. Lines ending in `--run` perform real extraction or input preparation. Lines with `--check-only` execute input checks on CPU. The remaining training and baseline lines are previews. Graph comparisons have their own selection step. A CPU-only release audit is described at the end of this document.

### Initialize the comparison workspace

Use the commands below with an authorized assembled input directory for the full study. For one task, follow its printed plan or add `--task TASK --comparisons` to both assets commands and `--task TASK` to the inputs command. The optional `--archive` on the plan selects a local provider ZIP. The optional `--raw` selects a GTEx source file, raw directory or raw ZIP.

```sh
python -m pip install -r requirements-comparisons.txt
python -m seqnetexpr.comparisons init --root ../study
python -m seqnetexpr.assets restore --root ../study/all --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../study/all
python -m seqnetexpr.comparisons inputs --root ../study
```

Restore provides the old chromosome manifests and original input tables. It includes both animal graph-node manifests, canonical mouse DNA and the matching mouse context table. The original human context table is separate. Inputs formerly reached through host-specific directory links are placed at paths that the programs read. [Raw sources and assembly versions](preparation.md) document the larger downloads. Use **one** of the two weight routes in the [reproduction guide](reproduction.md#step-1-extract-the-frozen-features) before extracting any relevant models.

### Baseline inputs

First build reference NT or AgroNT features for the selected species as in the [feature extraction guide](reproduction.md#step-1-extract-the-frozen-features). The one-hot producers for rice and zebrafish read the gene order from those embeddings. For the human 3 kb baseline, the archived ID reader also needs the GTEx v11 matrix. Run `python -m seqnetexpr.assets expression --root ../study/all --download-gtex` or supply `--gtex-only --source PATH` in place of the download flag. See the [GTEx instructions](data_access.md#human-3-kb-baseline). This raw input is only necessary for the affected rebuilds. Human and mouse Enformer use the supplied seed-42 manifests.

Use the following procedure with one species code at a time. Replace zea with human, mouse, sol, ara, sor, rice, zebrafish or crayfish as needed. Skip the genome download for rice and zebrafish when using their supplied 3 kb FASTA. Crayfish needs its uncompressed reference for the 3 kb rebuild.

```sh
python -m seqnetexpr.assets genome --root ../study/all --species zea
python -m seqnetexpr.prepare ml --root ../study/all --species zea --run
python -m seqnetexpr.prepare baseline --root ../study/all --species zea
python -m seqnetexpr.prepare baseline --root ../study/all --species zea --run
python -m seqnetexpr.prepare verify --root ../study/all --species zea
```

| Species | Original sequence preparation | ML inputs |
|---|---|---|
| Human and mouse | `sequence_extractor.py` makes the old sequence bank. `prepare_updated_baseline_inputs.py` adds human canonical targets. `prepare_updated_deepcba.py` makes PPI pairs. | `prepare ml` restores the two historical target tables. To recompute them, omit this restore before the baseline step. The legacy input CSV files are supplied. The earlier producer is `human_mouse/create_basic_feature.py`. |
| Four non-rice plants | `sequence_extractor.py` uses the leaf order and category all. The single bank is shared across tissues. `sequence_extractor_DeepCBA.py` reads the old PPI files under `../plant/ppi_data`. | The eight original tables are in `new_plant/generated_features`. Restore the eight complete tables into `journal_materials/plant_ml_complete_features` with `prepare ml`. The original regeneration code is `journal_materials/build_complete_plant_ml_features.py`. Use the directory specified by the baseline record. |
| Rice and zebrafish | `build_rice_onehot.py` and `build_fish_onehot.py` take the archived 3 kb FASTA and the reference gene order. | Supply the prepared ML tables or follow the original builders. |
| Crayfish | The original dual-window extractor runs in scratch space. The wrapper compares decompressed 6 kb records and installs the 3 kb tensor only after both checks pass. The original scripts read the supplied STRING neighbor sequence table for paired inputs. | The original baseline computes the target features from its inputs. |

The [16 immutable storage digests](../configs/sequence_tensors.json) cover the largest tensor storage in each original sequence file, about 28.3 GB in total. This check deliberately excludes file timestamps and metadata. It does not independently prove label and gene order. Use the separate task input and split checks. If a producer creates a different tensor, retain its diagnostics and inspect the source versions before training. Run `verify` on a completed directory or use a new one for another extraction.

## Enformer for human and mouse

The archived 30 September extraction ran `prepare_enformer_sequences.py`, then `extract_enformer_features_from_cache.py` with batch size 1. The native call uses the literal provider name `EleutherAI/enformer-official-rough`. The archived enformer-pytorch 0.8.11 loader switches on TF gamma for that name. Passing a filesystem path as the model name can change the calculation.

The archived default pointer and offline Transformers resolver select revision `affe5713ae9017460706a44108289b13c5fee16c` with config.json and pytorch_model.bin. A separate pull-request snapshot stores model.safetensors at `8df7869597ed37f4a4f283f4491ab555244d8820`. All 570 tensors by name match, including 283 aliases of 287 stored tensors. The old feature files do not record the serialization opened at runtime. Use the pinned main revision for a new run. [Matrix and loader fingerprints](../configs/enformer.json) and [provider inventory](../configs/upstream_archive.json) are included.

The unified installer stages both Enformer revisions. Skip installation if you already selected `--encoder all`. Authorized users can append `--archive ../SeqNetExpr_upstream_weights.zip` for offline installation.

```sh
python -m seqnetexpr.assets weights --root ../study/all --encoder enformer
python -m seqnetexpr.enformer equivalence --root ../study/all
```

For only the main revision without the format comparison, the original provider command remains available.

```sh
python -m seqnetexpr.enformer fetch --root ../study/all
```

After either weight route, the following offline check loads the model on CPU and checks the resolved revision and TF gamma mode in all 11 attention blocks. It needs the comparison dependencies. It requires no genomes and computes no predictions.

```sh
python -m seqnetexpr.enformer probe --root ../study/all
```

Download both corresponding genomes and annotations first. In a fresh extraction root, run the following. To process just one species, add `--species human` or `--species mouse` to both lines. Staging uses a separate offline Hub tree, preserves the provider name and checks the runtime code and gamma table. Both 196,608 bp sequence caches together occupied about 7.09 GB. The feature comparison reports maximum and mean absolute differences from the historical float32 arrays. Any numerical mismatch is reported as an exact-reproduction failure.

```sh
python -m seqnetexpr.enformer extract --root ../study/all --run
python -m seqnetexpr.enformer check --root ../study/all
```

The extract command checks the full result against the historical matrices. Both species are reported even if their values differ. Any numerical difference returns a nonzero exit code. The relative L2 error is the Euclidean norm of the difference divided by the norm of the original matrix. The original and new values are kept separately. Before attempting a second extraction, use `enformer check` to inspect the saved output.

For the full comparison checklist using the **archived Enformer matrices**, use a new parent directory. This changes only the Enformer step.

```sh
python -m seqnetexpr.plan --task all --root ../reference-study --comparisons --reference-enformer
```

Alternatively, to reproduce the downstream baseline using the **original frozen matrices**, run these commands after restore in a separate clean workspace. This route performs no Enformer inference and does not verify a new extraction. Both matrix and ordered gene-ID digests are checked. The stored arrays contain 18,430 × 485 values for human and 17,638 × 43 for mouse.

```sh
python -m seqnetexpr.enformer reference --root ../study/all
python -m seqnetexpr.enformer check --root ../study/all
```

## PlantCAD2 runtime

The PlantCAD2 run used Linux, Python 3.12, PyTorch 2.6.0+cu124, Transformers 4.38.2, mamba-ssm 2.2.6.post3 and causal-conv1d 1.7.0+cu.12.4.torch.2.6. Select compatible compiled packages for the local PyTorch, CUDA and Python versions. The Caduceus-Ph environment below uses a different build. Keep both out of the base environment.

For a comparison workspace named `../study`, install the two trusted PlantCAD2 wheels into the indicated directory. Set the two shell variables to the local wheel files first. A separate interpreter with the same dependencies is also supported when the directory is absent.

```sh
python -m pip install --no-deps --target ../study/operations/plantcad2_runtime "$MAMBA_WHEEL" "$CONV_WHEEL"
PYTHONPATH=../study/operations/plantcad2_runtime python -c 'import torch, selective_scan_cuda, causal_conv1d_cuda'
```

The extraction command sets this directory on the child process's Python path only for PlantCAD2. Use a trusted installation. The Git repository does not include compiled libraries.

## Frozen windows and matched network controls

The [36 comparison recipes](../configs/cache_recipes.json) have one group per species and assigned alternative encoder. Use the plan for exact keys. Repeat the following sequence once per encoder and species after reference extraction. For four non-rice plants, first generate the shared 6 kb sequence table. For the other species, restore already supplies the relevant DNA.

```sh
python -m seqnetexpr.prepare windows --root ../study/all --species zea --run
python -m seqnetexpr.extract --root ../study/all --task zea_leaf_b --encoder plantcad2 --run
python -m seqnetexpr.windows --root ../study --model plantcad2 --species zea --controls
```

For a group in [the 24 control groups](../configs/control_cache_sha256.json), use `--controls`. This verifies complete chunks, finite features, offsets, full 6 kb coverage, dimensions, tokenizer limits and the SHA-256 of ordered gene IDs. It creates a separate receipt and links the checked files into the historical batch layout, copying them if hard links are unavailable. Config paths can change across machines. The optional `--exact` flag requires byte equality of the serialized chunks. Every recipe records a group digest. Compute SHA-256 over the sorted chunk filenames, each followed by one space, its lowercase SHA-256 and an LF. This covers 17,044 files across 36 groups. The config file is checked separately. Local checks alone cannot prove numerical equality.

For fresh runs the graph preview selects `train_rebuilt.py` when a local receipt exists. It is generated from the checked native completion driver with one replacement, the old transfer-marker check. It rechecks the inventory and hashes before fitting. The historical program is retained intact. No fake historical marker is written. Keep the local and historical copies in separate workspaces. For the three crayfish groups and nine extension groups use the same check without `--controls`.

## PlantGFM and Caduceus-Ph

The historical extension command uses the parent directory under `operations/seqnetexpr_backbone_extension/real_run_20261208/<model>/features`. The encoder appends the model and species itself. The launcher supplies this path and the recorded batch and chunk sizes. PlantGFM used batch size 4. Caduceus-Ph used batch size 16 and the compiled Mamba backend. Both used 64 genes per chunk. The extension installers verify the original provider files and retain the exact archived source manifests. The manifests also list upstream packaging metadata, including .gitattributes, which is not a runtime input.

Use a separate Caduceus extraction environment with Python 3.12, PyTorch 2.6.0+cu126 and compiled mamba-ssm 2.2.5. The archived Linux wheel was `mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl`. Use compatible runtime libraries and keep this environment separate from the main one. Confirm that the binary extension imports in that environment. The reference scan yields a distinct execution path. Return to the main environment for model fitting. PlantGFM used PyTorch 2.6.0+cu124.

The original PlantGFM follow-up reads protocols, split audits, predictions and records produced by the preceding supplementary fits. Finish all 18 plant tasks using the `--paper-supplement` commands before requesting that grid. The original follow-up expects 198 previously completed seed runs and 180 pending runs. Do not create placeholders or transfer an old validity marker. [Comparison selection](comparisons.md) explains the table-specific commands.

## Read the training inputs without fitting

Run from the checkout after the preparation and feature steps. Use the parent of `all/` and `operations/` for both checks.

```sh
python -m seqnetexpr.check_baselines --root ../study --task zea_leaf_b
python -m seqnetexpr.check_network --root ../study --task zea_leaf_b
python -m seqnetexpr.check_network --root ../study --species zea
```

The baseline check reads the original sequence and ML inputs and verifies the main storage of each sequence tensor. It calls the native readers and split routines in a fresh process per task. For every method and seed it checks train, validation and test sizes, disjoint genes and the sorted test identifiers against the archived task. For human and mouse it also checks the Enformer values and track selection against the original matrices. If a fresh extraction differs, keep it for comparison. To test the reference route, restore the archived Enformer matrices in a **separate** clean tree. Across the 636 historical baseline records, 252 have per-gene checks and 384 have only archived seed-level metrics. Reconstructing the input split cannot recover missing per-gene predictions.

The network check reads the primary features, four alternative window sets and the native network and labels. It checks each split, target labels, edge indices, feature coverage, finite values and node order. For every task and encoder, it checks the recorded set of comparison conditions. Crayfish has no TF-only condition. The check stops before model fitting. The separate [command registry](comparisons.md#network-and-architecture-experiments) records the architecture and training arguments. A matching input audit alone does not establish equal embeddings or equal scores.

## Offline checks

```sh
python -m unittest discover -s tests -p test_release.py
python -m unittest discover -s tests -p test_cache_replay.py
python -m unittest discover -s tests -p test_provider_weights.py
python -m seqnetexpr.comparisons check
python -m paper.check_entrypoints
```

The last check requires the research and comparison dependencies. It intercepts native parsers without fitting. The argument-free rice and fish builders are verified independently. The Linux no-fit audit covered 53 entry points and 967 argument combinations. Both Enformer stages were checked separately against the AutoDL environment. Archived rice and zebrafish embeddings allowed a one-hot rebuild with identical storage hashes. In a clean environment, the two Arabidopsis baseline tensors rebuilt from the downloaded reference and supplied inputs also matched their recorded storage hashes. Use new, task-specific predictions for the final comparison. Stored metrics alone cannot confirm reproduction.

