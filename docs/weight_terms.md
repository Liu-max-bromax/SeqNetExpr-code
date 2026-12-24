# Pretrained models and upstream terms

SeqNetExpr distributes a [file list with checksums](../configs/upstream_archive.json). The standard installer requests files from the repositories in this table using the exact revisions shown. Model authors retain their own terms. This project grants no additional rights to their weights, tokenizers, source code or training data. The authors' fitted expression predictors are excluded.

## Sources and license evidence

Follow each revision link for the model card and files that accompany that specific snapshot. A model card label describes the provider's stated terms. A source file header or separate code repository can have different terms from the checkpoint.

| Key | Original repository at the study revision | License evidence |
|---|---|---|
| `nt` | [InstaDeepAI/nucleotide-transformer-2.5b-multi-species · b746b125aa](https://huggingface.co/InstaDeepAI/nucleotide-transformer-2.5b-multi-species/tree/b746b125aacd1b0970c05a32fd71ba726754542e) | CC BY-NC-SA 4.0 on the model card |
| `agront` | [InstaDeepAI/agro-nucleotide-transformer-1b · b0e1ea1f53](https://huggingface.co/InstaDeepAI/agro-nucleotide-transformer-1b/tree/b0e1ea1f53a2bf5bb29f8eab7a7e553bf06c1ab1) | CC BY-NC-SA 4.0 on the model card |
| `dnabert2` | [zhihan1996/DNABERT-2-117M · 7bce263b15](https://huggingface.co/zhihan1996/DNABERT-2-117M/tree/7bce263b15377fc15361f52cfab88f8b586abda0) | Apache 2.0 in the [repository LICENSE](https://huggingface.co/zhihan1996/DNABERT-2-117M/blob/7bce263b15377fc15361f52cfab88f8b586abda0/LICENSE). No separate license tag on the card. |
| `gena` | [AIRI-Institute/gena-lm-bert-base-t2t-multi · 4633e5a1ad](https://huggingface.co/AIRI-Institute/gena-lm-bert-base-t2t-multi/tree/4633e5a1ada905bb7afee6877d71cc12578a95a5) | No checkpoint license tag on the card. The MIT code license is separate. |
| `plantgfm` | [hu-lab/PlantGFM · 9950a2cd5d](https://huggingface.co/hu-lab/PlantGFM/tree/9950a2cd5dee3f90bcec8704e345fbacea869f15) | No checkpoint license tag on the card. |
| `hyenadna` | [LongSafari/hyenadna-small-32k-seqlen-hf · 8fe770c78e](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen-hf/tree/8fe770c78eb13fe33bf81501612faeddf4d6f331) | BSD 3-Clause on the model card |
| `plantcad2` | [kuleshov-group/PlantCAD2-Small-l24-d0768 · f756c255cb](https://huggingface.co/kuleshov-group/PlantCAD2-Small-l24-d0768/tree/f756c255cb76e9f538c3acec04acf4214ed03fb3) | Apache 2.0 on the model card |
| `caduceus_ph` | [kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 · b0477522ac](https://huggingface.co/kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16/tree/b0477522ac5d044ad03578aa724ec8e4bdbd405b) | Apache 2.0 on the model card |
| `enformer` main | [EleutherAI/enformer-official-rough · affe5713ae](https://huggingface.co/EleutherAI/enformer-official-rough/tree/affe5713ae9017460706a44108289b13c5fee16c) | CC BY 4.0 on the model card |
| `enformer` comparison | [EleutherAI/enformer-official-rough · 8df7869597](https://huggingface.co/EleutherAI/enformer-official-rough/tree/8df7869597ed37f4a4f283f4491ab555244d8820) | CC BY 4.0 on the model card |

The main group contains `nt` and `agront`. The all group also includes the six other encoders and the two stored Enformer formats. Enformer uses the main revision for extraction. The extra safetensors file is used for the format comparison only.

## Use and sharing

- Read the [Hugging Face terms](https://huggingface.co/terms-of-service) and applicable model terms before downloading or using a model. A public download alone does not establish permission to republish a checkpoint. Use only the files you are authorized to obtain. If a provider requires approval, request access on the provider's page and authenticate locally using the [Hub instructions](https://huggingface.co/docs/hub/models-gated). Never put a token in a command committed to this project.
- For [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), respect the noncommercial condition. When sharing, provide attribution, link the license and identify changes. Apply the required share-alike terms to adaptations you share. For [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), preserve attribution, license information and change notices.
- For files covered by [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), observe its license, modification, attribution and applicable NOTICE requirements. Preserve the required notices, terms and disclaimer for [BSD 3-Clause](https://opensource.org/license/bsd-3-clause).
- For GENA-LM and PlantGFM, confirm any proposed redistribution with the rights holder before mirroring. The [GENA-LM repository](https://github.com/AIRI-Institute/GENA_LM/blob/main/LICENSE) contains a code license. Its coverage of the separately hosted model files has not been established. The [PlantGFM project](https://github.com/hu-lab-PlantGFM/PlantGFM) and its model card are separate sources.
- Keep the combined private ZIP out of public Git history, release attachments and public archives. Provide the [downloader instructions](encoders.md#provider-access) and upstream links. If a mirror is later authorized, review the exact files and their notices individually before release.

## What the installer checks

The installer checks byte counts and SHA-256 hashes for all selected files, including provider Python files and tokenizers. A checksum verifies the identity of a file. It cannot grant a license or establish that code is safe to execute. Review the provider code before running the feature extractors. Download and verification commands never import that code or launch model inference.
