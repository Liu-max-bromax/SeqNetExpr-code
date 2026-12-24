# Rebuild the data behind the training inputs

Training and feature extraction use the versioned [input manifest](../configs/assets.json). Supply assembled files through `assets restore --source PATH`. The original builders below document the paths, releases and preprocessing needed for reconstruction. Keep reconstructed inputs in a scratch workspace.

## Raw expression files

Use [the source and rights register](data_access.md) to check the allowed scope of each input. Ordinary training uses prepared labels. For the human 3 kb baseline, run `python -m seqnetexpr.assets expression --root ../study/all --download-gtex` in an initialized comparison tree. For a local file, replace `--download-gtex` with `--gtex-only --source PATH`.

For an independent source check, run these commands from the repository root with a **new** directory. Some archived preparation programs overwrite outputs. Never run them on the original experiment or your reference run. The source directory is named `all` because the original second crayfish cohort is a sibling of that directory. The commands do not fit a model.

```sh
python -m seqnetexpr.reproduce init --root ../rebuild/all
python -m seqnetexpr.assets restore --root ../rebuild/all --source ../authorized-inputs
python -m seqnetexpr.assets verify --root ../rebuild/all
python -m seqnetexpr.assets expression --root ../rebuild/all --download-gtex
python -m seqnetexpr.assets expression --root ../rebuild/all --source ../authorized-raw
```

The full command verifies all [five registered source files](../configs/private_expression_files.json). Supply an authorized directory with the recorded layout or a verified archive. GTEx can be installed in the preceding step from its official source.

To restore the original crayfish files, use `python -m seqnetexpr.assets expression --root ../rebuild/all --crayfish-only --source ../authorized-raw`. The installer checks both matrices by SHA-256. The A file is installed under `all/crayfish/` and the B file beside `all/`. Use the label builders in a separate scratch directory.

### Zebrafish source snapshots

Run these commands from the checkout after initializing `../rebuild/all`. Supply the two Bgee v15.2 files and the original NCBI snapshot separately.

```sh
python -m seqnetexpr.assets expression --root ../rebuild/all --bgee-only --source ../authorized-raw
python -m seqnetexpr.assets genome --root ../rebuild/all --species zebrafish --mapping-only --source ../reference-downloads
```

| Snapshot | Installed path relative to `all/` | Source and verification |
|---|---|---|
| Bgee processed expression | `journal_materials/zebrafish_bgee_trial/raw/Danio_rerio_RNA-Seq_read_counts_TPM.tar.gz` | Bgee v15.2, ENA ERP121186. [Bgee downloads and CC0](https://www.bgee.org/download/processed-expression-values), [recorded hashes](../configs/private_expression_files.json) |
| Bgee experiments and libraries | `journal_materials/zebrafish_bgee_trial/raw/Danio_rerio_RNA-Seq_experiments_libraries.tar.gz` | Bgee v15.2, ENA ERP121186. [Bgee downloads and CC0](https://www.bgee.org/download/processed-expression-values), [recorded hashes](../configs/private_expression_files.json) |
| NCBI Gene to Ensembl mapping | `new_zebrafish/raw/ncbi/gene2ensembl.gz` | Exact 316,933,435-byte file from the original experiment archive. [Provenance and SHA-256](../configs/genomes.csv), [NCBI data policy](https://www.ncbi.nlm.nih.gov/home/about/policies/) |

Both commands install and verify the original archive bytes. For the mapping, `--include-raw` uses the same snapshot. The NCBI URL in the manifest records its origin. The file served there changes over time.

For dataset A the archived builder removes the prefix and text after the first dot in its join key. This groups two original ID pairs, ND-B14 with ND-B14.5B and c12.1 with c12.2. It averages matching rows within each sample, applies the log transform and then averages across samples. Dataset B joins on full gene IDs. Preserve these historical rules for replay. For a new species require a reviewed ID mapping and reject accidental collisions.

The following paths refer to `../rebuild/all`. Use the original input for each task. A and B denote the recorded datasets and are not interchangeable. Run the original programs in their own scratch copy. Compare regenerated labels by ordered gene ID and value, preserving the supplied training files even if only the last decimal place differs.

| Species and cohort | Archived source and entry point |
|---|---|
| Human and mouse A | GTEx v11 and E-GEOD-70484 under `human_mouse/`. Use `save_labels` in [rebuild_human_mouse_canonical.py](../research/cross_species_v2/rebuild_human_mouse_canonical.py) for canonical gene IDs. Its full historical main also creates earlier graphs. Use the final builder below for the model graphs. |
| Human and mouse B | HPA and E-MTAB-2801 under `journal_materials/`. The original trial programs are referenced by [check_alternative_labels](../paper/check_alternative_labels.py). Run the check with both species' features present, as described in the [input guide](inputs.md). |
| Maize, Arabidopsis, tomato and sorghum A | Place the eight original leaf and root count tables from the deepCRE study in `new_plant/tpm_counts/`. Use the native label routines and the task-specific eligibility rules. |
| Same four plants B | [build_external_labels.py](../research/new_plant/external_expression/build_external_labels.py) reads the four expression studies and the archived tomato support files in `ebi_raw/`. Use `--output-dir` to keep the reconstructed labels separate. |
| Rice and zebrafish A | [prepare_new_species.py](../research/prepare_new_species.py) reads E-MTAB-2037 and E-ERAD-475, respectively. Selected group IDs are fixed in the original function. The source column is a median despite the historical output heading. |
| Zebrafish B | The two Bgee archives feed [prepare_labels.py](../research/journal_materials/zebrafish_bgee_trial/prepare_labels.py). The alternative task has eight tissues. |
| Crayfish A | [build_crayfish](../research/cross_species_v2/build_labels.py) reads `crayfish/gene.tpm.matrix.annot.xls` and the original target ID list. It uses 411 expression columns. Keep the 400-individual VCF-matched analysis separate. |
| Crayfish B | [build_labels.py](../research/journal_materials/crayfish_b/build_labels.py) reads `../gene.tpm.matrix.annot.xls` with 50 CD samples and checks the A targets and partitions. |

The following example avoids invoking the obsolete graph routines when checking the three animal A label builders.

```sh
cd ../rebuild/all
(cd cross_species_v2 && python -c 'import rebuild_human_mouse_canonical as h, build_labels as b; h.save_labels("human",h.CONFIG["human"]); h.save_labels("mouse",h.CONFIG["mouse"]); b.build_crayfish()')
python new_plant/external_expression/build_external_labels.py --output-dir ../plant_label_check
python journal_materials/crayfish_b/build_labels.py
python journal_materials/zebrafish_bgee_trial/prepare_labels.py
```

For an exact reproduction of the paper's input bytes, return to the untouched reference run. A source audit cannot replace the seed-specific checks in [paper/check_inputs.py](../paper/check_inputs.py).

## Genomes, annotation and network sources

[Download table](../configs/genomes.csv) lists the exact target paths, actions, sizes and SHA-256 values for nine reference assemblies and annotations, the crayfish proteome, two full STRING releases and an NCBI mapping. Sources include [GENCODE human](https://www.gencodegenes.org/human/release_49.html), [GENCODE mouse](https://www.gencodegenes.org/mouse/release_M38.html), [Ensembl](https://www.ensembl.org/info/data/ftp/index.html), [RefSeq](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_040958095.1/) and [STRING](https://string-db.org/cgi/download). Where the action is `gunzip`, the hash describes the unpacked file. A mismatch stops the install. See the [zebrafish source snapshots](#zebrafish-source-snapshots) for the pinned mapping.

Run from the repository root. A standard genome request obtains FASTA and annotation. Add `--include-raw` only for rebuilding source files. For rice and zebrafish, [prepare_new_species.py](../research/prepare_new_species.py) alone only requires the two additional `raw_network` files to reconstruct the PPI graphs. The separate mapping is optional for that step. The training route already has the processed graphs.

```sh
python -m seqnetexpr.assets genome --species zea --root ../rebuild/all
python -m seqnetexpr.assets genome --species rice --root ../rebuild/all --network-only
python -m seqnetexpr.assets genome --species zebrafish --root ../rebuild/all --network-only
```

| Network family | Input, original producer and output |
|---|---|
| Human, mouse and four non-rice plants | [build_final_networks.py](../research/cross_species_v2/network_sources/build_final_networks.py) reads legacy PPI **node order** from `cross_species_v2/graphs/`, source records, mapping tables and chromosome partitions. The 12 final PPI and TF objects are `cross_species_v2/network_sources/processed/graphs/*_strict.pt`. The maize PPI and TF mappings come from different files. |
| Rice and zebrafish | [prepare_new_species.py](../research/prepare_new_species.py) produces STRING edges at 700. [prepare_rice_tf.py](../research/prepare_rice_tf.py) and [prepare_zebrafish_tf.py](../research/prepare_zebrafish_tf.py) use PlantRegMap and TFLink with the archived mappings. Preserve edge direction. |
| Crayfish | [prepare_string_ppi_graph.py](../research/new_crayfish/prepare_string_ppi_graph.py) uses the archived STRING upload result and its own representative protein mapping. The final graph contains PPI edges only. A generic public species network cannot replace that upload. |

Run the following only in a fresh scratch copy after source preparation. For rice and zebrafish the sequence producers are [extract_new_species_sequences.py](../research/extract_new_species_sequences.py) and [derive_new_species_3kb.py](../research/derive_new_species_3kb.py). The [split builder](../research/build_new_species_splits.py) is included for provenance. Use the supplied fixed splits for the reference run.

```sh
cd ../rebuild/all
python cross_species_v2/network_sources/build_final_networks.py
python prepare_new_species.py
python prepare_rice_tf.py
python prepare_zebrafish_tf.py
python new_crayfish/prepare_string_ppi_graph.py --output ../crayfish_network_check
```

Compare PyTorch graphs by ordered genes and edge index. The serialized containers may differ in metadata. Some historical reports embed local paths and timestamps. Keep those reports out of any public distribution.

