# Reproducing SeqNetExpr

[Project overview](../README.md) · [Study tasks](../configs/tasks.csv) · [New species guide](new_species.md)

Run all commands from the repository root.

SeqNetExpr predicts gene expression from frozen DNA sequence features and gene networks. The [task registry](../configs/tasks.csv) covers nine species, 18 primary tasks and eight supplementary tasks. Each task uses the recorded seeds 42, 456 and 1024. The experimental workflow has two steps. Extract frozen sequence features, then train the graph model selected for that task.

**Public code release.** File layouts, entry points and checksums follow the historical experiments. In the commands below, `../authorized-inputs` is an external directory containing the assembled files for the requested task at the paths in the [input manifest](../configs/assets.json). Use the [data access guide](data_access.md) for sources and applicable permissions. Author-trained checkpoints may be generated with the original training programs.

## Start here

| Goal | Starting point | What is needed |
|---|---|---|
| Inspect tasks, paper records and file requirements | [Offline checks](#offline-checks) | Python 3.12, no model downloads |
| Prepare a new species | [Input formats and intervals](#using-a-new-species) | Matching genome, gene table, labels and prior edges |
| Locate the original crayfish data | [Dataset A and B](#original-crayfish-expression-files) | Authorized private data access |
| Restore the zebrafish expression archives and NCBI mapping | [Zebrafish source snapshots](preparation.md#zebrafish-source-snapshots) | The pinned files from the data providers or an authorized archive |
| Prepare the first reference task | [Rice leaf example](#rice-leaf-example) | The rice input bundle, Linux and the core environment. GPU and AgroNT weights are needed for the extraction run |
| Select another task | [Task plans](#task-plans) | Species bundle, [reference downloads](../configs/genomes.csv) when requested and the matching [encoder](encoders.md) |
| Compare models and graph variants | [Cache and runtime guide](cache_replay.md), [baseline and ablation index](comparisons.md) | The corresponding feature caches and comparison packages. The human 3 kb preparation additionally uses GTEx v11 |
| Trace an interpretation result | [Panel register](../configs/interpretation_panels.csv), [analysis guide](interpretation.md) | Source and metadata for inspection. Recalculation needs the dedicated analysis models and matching features |

## Original crayfish expression files

The two original sample-level TPM matrices require authorization. They are tab-delimited text despite the `.xls` extension. Preserve the original headers, gene IDs and numeric values.

| Dataset | File relative to an authorized raw-source directory | Expression columns selected by the original reader |
|---|---|---|
| A | `all/crayfish/gene.tpm.matrix.annot.xls` | 411 columns in the Python slice `header[4:415]` |
| B | `gene.tpm.matrix.annot.xls` | 50 columns matching the original CD sample pattern |

The files have the same name and different contents. Preserve the directory layout and supply an authorized raw-source directory or ZIP to check the [source hashes](../configs/private_expression_files.json).

```sh
python -m seqnetexpr.reproduce init --root ../crayfish-source/all
python -m seqnetexpr.assets restore --root ../crayfish-source/all --task crayfish_a crayfish_b --source ../authorized-inputs
python -m seqnetexpr.assets expression --root ../crayfish-source/all --crayfish-only --source ../authorized-raw
```

The last command copies and checks the matrices without recomputing labels. [Dataset A](../research/cross_species_v2/build_labels.py) and [dataset B](../research/journal_materials/crayfish_b/build_labels.py) use different ID handling. Training uses archived gene-level targets. The population analysis uses 400 matched individuals. Do not substitute that subset for the 411 expression columns. Individual matrices remain restricted even when a manuscript table reports gene averages. See [source reconstruction](preparation.md).

## Using a new species

Start with one assembly, a matching gene annotation, expression measurements and a prior gene network. Use the same gene ID in every file. Include labeled protein-coding targets and the additional genes needed as neighbors. Use the annotated gene boundaries on the reference genome in the direction of transcription.

| Sequence block | Bases before the boundary | Bases after the boundary | Position in model input |
|---|---:|---:|---|
| Transcription start site (TSS) | 2,000 | 1,000 | 1–3,000 |
| Transcription termination site (TTS) | 1,000 | 2,000 | 3,001–6,000 |

Concatenate **TSS first, then TTS**. For a minus-strand gene, reverse-complement each block separately. Keep both copies of any overlap. Pad missing flanking bases with N. Use genomic sequence, including any intronic positions within each window. The two blocks can be far apart on the chromosome.

Prepare the four tab-separated inputs shown in the [small example](../examples/new_species). `genes.tsv` gives 1-based inclusive gene boundaries and strand. `labels.tsv` gives the final log-scale expression targets for labeled genes only. For a single tissue with replicate TPM measurements following the crayfish convention, compute the mean of `log2(TPM + 1)` across replicates. Preserve zero expression and omit missing targets. Supply each unordered association once in `ppi.tsv`. If available, supply directed regulator-to-target pairs in `tf.tsv`.

```sh
# Check the included synthetic tables without needing a genome or model.
python -m seqnetexpr.new_species --input examples/new_species

# Substitute your own tables and matching, uncompressed genome FASTA.
python -m seqnetexpr.new_species --input ../my-species --genome ../assembly.fa --out ../prepared
```

The second command prepares strand-oriented sequences, aligned labels, network tables and three chromosome splits. All nine registered species and custom assemblies can use the same [6 kb window builder](new_species.md#use-the-same-coordinates-with-a-registered-assembly). Keep newly prepared inputs separate from the paper's versioned caches. The [new species guide](new_species.md) explains coordinates, expression transforms, file formats, encoder choice and integration with the native readers. The 26 paper tasks are pinned. Adding a directory alone does not register another training task.

## Offline checks

Run from the repository root. The following commands do not download data, extract features or launch training. A successful registry check does not establish model performance.

```sh
python paper/check_tables.py
python -m seqnetexpr.environment --records-only
python -m seqnetexpr.inputs
python -m seqnetexpr.reproduce list
python -m seqnetexpr.comparisons check
python -m seqnetexpr.interpretation
```

## Prepare an isolated Linux environment

The archived main setup used Python 3.12.3 and PyTorch 2.6.0 with CUDA 12.4. Start in a new virtual environment.

```sh
python -m venv ../seqnet-env
. ../seqnet-env/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-research.txt
python -m pip check
python -m seqnetexpr.environment --profile main --binary
```

If the PyTorch index is unreachable on Linux x86-64, install torch 2.6.0 from PyPI or a trusted mirror and check the actual CUDA build. Before any GPU run verify device availability on the intended compute node. The rice, zebrafish and primary crayfish extractors require CUDA. PlantCAD2 and Caduceus-Ph use separate compiled dependencies. See [environment profiles and recorded versions](environments.md). The older demo under examples/ has separate requirements.

## Task plans

Pick one plan. Each command prints a checklist only. Use a fresh parent for an independent run. The parent contains `all/` for the research programs and inputs and `operations/` for supplementary work. Review each line before execution. The printed checklist includes real feature extraction commands marked `--run`, training-input checks marked `--check-only` and training previews.

```sh
python -m seqnetexpr.plan --root ../study --task rice_leaf_a
python -m seqnetexpr.plan --root ../study --task human_a --comparisons
python -m seqnetexpr.plan --root ../study --task all --comparisons --reference-enformer --resume --source ../authorized-inputs
```

The full comparison plan covers 9 reference and 36 alternative feature extractions, 78 training checks, 78 main training previews and 212 baseline task-method previews. Several previews can use the same native batch. Select graph ablations and architecture comparisons from the [study index](../configs/comparison_index.csv). The `--reference-enformer` option uses the externally supplied historical CAGE matrices for the four Enformer baselines. Omit it to plan a new Enformer extraction and compare the resulting matrices separately. When the plan includes human baselines, it prints a command to obtain the original [GTEx v11 matrix](data_access.md#human-3-kb-baseline). Supply `--raw /path/to/original.gct.gz` to use an existing file.

## Rice leaf example

Use this example in a fresh directory, independently of the plan above. The following commands inspect, restore and verify the rice inputs from local files. They stop before encoder installation and model execution.

```sh
python -m seqnetexpr.inputs --task rice_leaf_a --files
python -m seqnetexpr.reproduce init --root ../private-run
python -m seqnetexpr.assets restore --root ../private-run --task rice_leaf_a --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../private-run --task rice_leaf_a
python -m seqnetexpr.assets preflight --root ../private-run --task rice_leaf_a
```

The rice example restores 11 prepared files. The same sequence set supports the root task. Task selection includes the species inputs shared across tissues and cohorts. Human B and mouse B validate their alternate labels together and therefore require both species. When requesting comparisons, pass `--comparisons` to both restore and verify alongside `--task`. Omit `--task` for the full private bundle of 184 files. [Additional source directories and attribution](data_access.md) describe how to supply matching authorized copies.

For human, mouse, maize, tomato, sorghum and Arabidopsis also install the pinned genome and annotation before extraction. For example, in another initialized work tree use `python -m seqnetexpr.assets genome --root ../study/all --species zea --resume` for maize. The other keys are `human`, `mouse`, `sol`, `sor` and `ara`. For offline installation replace `--resume` with `--source ../reference-downloads` and preserve provider filenames. Both routes verify installed files. Supply the matching prepared sequences for rice, zebrafish and crayfish.

The [preparation guide](preparation.md) describes the original label builders, the zebrafish source snapshots and the separate GTEx v11 download for full raw reconstruction.

## Step 1. Extract the frozen features

After initializing the working directory and installing the research requirements, review the [model terms](weight_terms.md). The installer downloads the exact provider files, checks their sizes and SHA-256 digests and places them where the original extractors expect them. Choose **one** scope. For the rice example use AgroNT alone.

```sh
python -m seqnetexpr.assets weights --root ../private-run --encoder agront
```

For all 26 main and supplementary prediction tasks, `--encoder main` installs NT and AgroNT (14.16 GB). To include all alternative encoders and the Enformer baseline, use the full command below (18.87 GB). Allow space for the Hub cache as well as the working copy.

```sh
python -m seqnetexpr.assets weights --root ../private-run --encoder all
```

Use `--list-only` to preview the versions and sizes, `--verify-only` to check installed files or `--offline` to install from a populated Hub cache. [Individual models and private offline installation](encoders.md#provider-access) are also supported. These commands never start an experiment.

Use nt for the four animal species and agront for the five plants. Preview the original script, execute the extraction, check the matrix and verify the task inputs in that order. Do not run overlapping writers against a shared cache.

```sh
python -m seqnetexpr.extract --root ../private-run --task rice_leaf_a
python -m seqnetexpr.extract --root ../private-run --task rice_leaf_a --run
python -m seqnetexpr.assets features --root ../private-run --task rice_leaf_a
python -m seqnetexpr.train --root ../private-run --task rice_leaf_a --seed 42 --check-only
```

**Stop here for an input audit.** The last command checks the archived source, output destination, feature matrix, labels, graph and partition fingerprints on CPU. It exits before dispatching a trainer. Without either mode flag, the dispatcher only prints the planned invocation. To verify all six rice task and seed combinations with the same newly extracted features, run the following.

```sh
for task in rice_leaf_a rice_root_a; do
  for seed in 42 456 1024; do
    python -m seqnetexpr.train --root ../private-run --task "$task" --seed "$seed" --check-only || exit 1
  done
done
```

Use the same frozen features across compatible tasks only when the gene order, sequence versions and context match. The reference extractor checks required files before launching and validates its output after returning. The input audit checks partition sizes, test gene membership, ordered target and label digests, graph index digests and feature dimensions. Human B and mouse B also use the alternative source check, which examines both species. Prepare both human and mouse features first when running those tasks.

The launcher uses the rice batch size of 64 from the full extraction log and the human batch size of 16 with 256 rows per chunk from the completed extraction record. Start with fresh output directories when moving from earlier launcher versions. The original scripts can resume older chunks without detecting a batch-size change.

For each of the 11 reference matrices, [feature_order.csv](../configs/feature_order.csv) records the shape, dtype, ordered gene ID digest and historical tensor digest. Gene IDs are hashed as UTF-8 with one LF per ID, including the last. Tensor bytes are hashed in row-major order, excluding container metadata. A different gene order, incomplete matrix, missing human graph context or unexpected mouse context fails the audit. The human graph needed 870 additional nodes. The mouse graph needed none. A tensor hash difference is reported separately because floating-point inference can vary across environments. A passed input check alone establishes neither identical feature values nor reproduced model metrics.

## Step 2. Train the selected model

The first line is a preview. The second line **starts training**. Each seed needs its own result directory. Never reuse results from a different cohort or task.

```sh
python -m seqnetexpr.train --root ../private-run --task rice_leaf_a --seed 42
python -m seqnetexpr.train --root ../private-run --task rice_leaf_a --seed 42 --run
python -m seqnetexpr.reproduce compare --root ../private-run --task rice_leaf_a --seed 42
```

Repeat for seeds 456 and 1024. The dispatcher uses the [historical settings](../configs/experiments.json). Before fitting it checks the data. After the native program exits it writes a result identity file alongside the JSON. The comparison command requires the matching identity record or the exact SHA-256 of the original archived result. It reports new minus archived R², Pearson and Spearman. Reading a historical record is a check of the reporting code only. See [reference values](../configs/reference_runs.csv).

## Baselines and ablations

Use a fresh comparison parent. This example verifies the local baseline inputs for rice. Follow the [cache guide](cache_replay.md) to build the reference features, sequence tensors and alternative encoder caches before executing any native comparison.

```sh
python -m pip install -r requirements-comparisons.txt
python -m seqnetexpr.environment --profile comparisons
python -m seqnetexpr.comparisons init --root ../comparison-run
python -m seqnetexpr.assets restore --root ../comparison-run/all --task rice_leaf_a --comparisons --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../comparison-run/all --task rice_leaf_a --comparisons
python -m seqnetexpr.comparisons inputs --root ../comparison-run --task rice_leaf_a
```

After preparing the required caches, check the baseline and network inputs. The network check uses the reference and four alternative encoders for the selected species.

```sh
python -m seqnetexpr.check_baselines --root ../comparison-run --task rice_leaf_a
python -m seqnetexpr.check_network --root ../comparison-run --task rice_leaf_a
```

See [Table S2](../configs/table_s2.csv) and [comparison command examples](comparisons.md). Human and mouse Enformer have separate [reference and fresh-extraction paths](cache_replay.md#enformer-for-human-and-mouse). Preserve the original TF gamma behavior and distinguish a verified reference matrix from a new extraction.

## Gradients and neighbor importance

The [panel guide](interpretation.md) links 16 figure components to their gradient and neighbor importance source programs. Analysis partitions and prediction heads differ from those used for the performance tables.

```sh
python -m pip install -r requirements-interpretation.txt
python -m seqnetexpr.environment --profile interpretation
python -m seqnetexpr.interpretation --panel 5h
python -m seqnetexpr.interpretation --panel 6b
python -m seqnetexpr.folds --scope human-maize --init ../pair-analysis --recipe-source ../authorized-recipes
python -m seqnetexpr.assets restore --root ../pair-analysis/all --task human_a zea_leaf_b --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../pair-analysis/all --task human_a zea_leaf_b
```

This example stages the paired inputs and prints training commands. It does not train or load the 23 historical heads. For authorized users, `--scope crayfish` prepares only the separate crayfish recipes. The default `--scope all` preserves the original complete staging path. Use [the guide](interpretation.md#scoped-preparation) to select the corresponding weights and features. Comparing an old head to new embeddings requires an explicit compatibility check.

## Verification scope

[Verification notes](../paper/README.md) distinguish file and command checks, historical results and new runs. The [reference runs](../configs/reference_runs.csv) contain archived metrics. Directories that contain only a restored input or command preview are not evidence of a new fit. The following tests require no training.

For a checkout-only audit, verify the prepared inputs and the registries before running any native model command.

```sh
python -m seqnetexpr.comparisons init --root ../input-audit
python -m seqnetexpr.assets restore --root ../input-audit/all --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../input-audit/all
python -m seqnetexpr.comparisons inputs --root ../input-audit
python -m seqnetexpr.comparisons check
python -m seqnetexpr.interpretation
```

Use `assets weights --encoder all --verify-only` with the same `--root` after installing provider artifacts. The stronger `train --check-only`, `check_baselines` and `check_network` steps also read frozen features or method-specific caches. Follow the [cache guide](cache_replay.md) to locate or prepare those files. Historical interpretation model pairing additionally requires the matching private checkpoints described in the [analysis guide](interpretation.md#historical-model-and-feature-check).

```sh
python -m unittest discover -s tests -p test_packaging.py
python -m unittest discover -s tests -p test_release.py
python -m unittest discover -s tests -p test_provider_weights.py
```

Use `python -m paper.check_entrypoints` in the appropriate Linux environment to verify native argument parsers. Unrestricted test discovery includes a synthetic fitting test. Select individual test files for a no-fit audit.
