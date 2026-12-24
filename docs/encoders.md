# Upstream encoder weights

Figure 3 uses five encoders per group. DNABERT-2 and GENA are shared. The registry identifies each original provider. Follow the terms and attribution guidance on its model card.

| Encoder | Scope | Original upstream source | Historical revision | Supported here |
|---|---|---|---|---|
| NT (`nt`) | Animals | [InstaDeepAI/nucleotide-transformer-2.5b-multi-species](https://huggingface.co/InstaDeepAI/nucleotide-transformer-2.5b-multi-species) | [b746b125aa](https://huggingface.co/InstaDeepAI/nucleotide-transformer-2.5b-multi-species/tree/b746b125aacd1b0970c05a32fd71ba726754542e) | Original reference extractor |
| AgroNT (`agront`) | Plants | [InstaDeepAI/agro-nucleotide-transformer-1b](https://huggingface.co/InstaDeepAI/agro-nucleotide-transformer-1b) | [b0e1ea1f53](https://huggingface.co/InstaDeepAI/agro-nucleotide-transformer-1b/tree/b0e1ea1f53a2bf5bb29f8eab7a7e553bf06c1ab1) | Original reference extractor |
| DNABERT-2 (`dnabert2`) | Both | [zhihan1996/DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M) | [7bce263b15](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0) | Original comparison extractor |
| GENA (`gena`) | Both | [AIRI-Institute/gena-lm-bert-base-t2t-multi](https://huggingface.co/AIRI-Institute/gena-lm-bert-base-t2t-multi) | [4633e5a1ad](https://huggingface.co/AIRI-Institute/gena-lm-bert-base-t2t-multi/tree/4633e5a1ada905bb7afee6877d71cc12578a95a5) | Original comparison extractor |
| HyenaDNA (`hyenadna`) | Animals | [LongSafari/hyenadna-small-32k-seqlen-hf](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen-hf) | [8fe770c78e](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen-hf/tree/8fe770c78eb13fe33bf81501612faeddf4d6f331) | Original comparison extractor |
| Caduceus-Ph (`caduceus_ph`) | Animals | [kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16](https://huggingface.co/kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16) | [b0477522ac](https://huggingface.co/kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16/tree/b0477522ac5d044ad03578aa724ec8e4bdbd405b) | Original comparison extractor |
| PlantCAD2 (`plantcad2`) | Plants | [kuleshov-group/PlantCAD2-Small-l24-d0768](https://huggingface.co/kuleshov-group/PlantCAD2-Small-l24-d0768) | [f756c255cb](https://huggingface.co/kuleshov-group/PlantCAD2-Small-l24-d0768/tree/f756c255cb76e9f538c3acec04acf4214ed03fb3) | Original comparison extractor |
| PlantGFM (`plantgfm`) | Plants | [hu-lab/PlantGFM](https://huggingface.co/hu-lab/PlantGFM) | [9950a2cd5d](https://huggingface.co/hu-lab/PlantGFM/tree/9950a2cd5dee3f90bcec8704e345fbacea869f15) | Original comparison extractor |

[Machine-readable registry](../seqnetexpr/encoders.json) with full pinned revisions, byte counts and SHA-256 digests. The hashes identify upstream files in the project records. They do not identify downstream predictors.

## Provider access

Run these commands from the checkout after installing the research dependencies. Use the initialized directory containing the original scripts. In a comparison workspace this is `../study/all`. The first command only displays the pinned versions and sizes.

```sh
python -m seqnetexpr.assets weights --root ../study/all --encoder all --list-only
python -m seqnetexpr.assets weights --root ../study/all --encoder all
python -m seqnetexpr.assets weights --root ../study/all --encoder all --verify-only
```

The full selection contains 72 provider files (18.87 GB). It includes the [Enformer baseline](https://huggingface.co/EleutherAI/enformer-official-rough), with two pinned revisions for the format check. See [provider terms and revision links](weight_terms.md) for all nine models.

| Selection | Files requested |
|---|---|
| `--encoder main` | NT and AgroNT, 16 files (14.16 GB) |
| `--encoder nt` or `--encoder agront` | Animal or plant reference encoder |
| `--encoder dnabert2 gena` | Only the two named models. Any combination of the listed keys is supported. |
| `--encoder enformer` | Both Enformer revisions, with separate output paths |
| `--encoder all` | All nine model families |

The installer uses the [Hugging Face client](https://huggingface.co/docs/huggingface_hub/guides/download) with fixed commit IDs, checks every listed file, and keeps the original directory structure including nested PlantGFM modules. A fresh full installation can occupy about 38 GB across the Hub cache and working tree. Keep additional space for temporary files. If interrupted, repeat the same command. Valid files are reused. A mismatched file stops installation and is left in place for inspection. Use a fresh directory if an existing file has a different identity. To use the local Hub cache without network access, add `--offline`. The earlier single-model command `python -m seqnetexpr.reproduce weights --root ../study/all --encoder nt` uses this same installer.

## Offline archive

The private [archive index](../configs/upstream_archive.json) covers all eight encoders plus two saved revisions of the Enformer baseline. Use `python -m seqnetexpr.assets weights --root ../private-run --archive ../SeqNetExpr_upstream_weights.zip --encoder all` to install all provider files. A single encoder key also works. The installer checks the complete ZIP and each extracted file. The Enformer revisions are kept in different subdirectories. One contains a safetensors file only. The original default resolves to `affe5713ae9017460706a44108289b13c5fee16c`. Both sets contain identical named tensor values. Use the [isolated Hub layout](cache_replay.md#enformer-for-human-and-mouse) to retain the native gamma setting.

Keep the archive private. Its use is limited to authorized copies. No fitted SeqNetExpr predictor is included.

## Extraction

The default task command follows each historical NT or AgroNT program, including distinct sequence caches, masking, truncation and pooling. Other backbones are optional feature comparisons. Select them with `extract --encoder KEY`. Training in the main dispatcher always uses the task's reference features. It does not switch to a comparison model implicitly.

* DNABERT-2, GENA, PlantCAD2 and HyenaDNA use [the original window extractor](../research/encoder_baselines/extract_window_embeddings.py) or its rice and zebrafish counterparts. See `source_paths`, `prepare_animal_context_sequences.py` and `prepare_plant_sequences.py` for additional sequence and node manifests, including `new_human_mouse/Results_HGNT_SequenceQuery_Softmax_300Epoch/{species}/seed_42/data/graph_node_manifest.csv`. Keep the original shared graph node order.
* PlantGFM and Caduceus-Ph use the [extension](../research/encoder_baselines/seqnetexpr_extension/encode.py). Keep separate caches. Caduceus-Ph requires its CUDA/Mamba stack. Provider implementations may require isolated environments and different Transformers versions. Do not assume every combination was evaluated or reproducible in one environment.
* Downloading a weight file does not verify the feature values. Compare the feature matrix and gene ordering against the preserved cache before claiming exact reproduction. Study-trained outputs are never fetched by these commands.
