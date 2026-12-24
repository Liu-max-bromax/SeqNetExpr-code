# Reconstructing the software environment

The experiment launchers target Linux x86-64 and Python 3.12.3. Check an existing environment with the commands below. These checks never run a prediction or fit a model.

| Profile | Direct requirements | Reference runtime |
|---|---|---|
| `main` | [Core](../requirements-research.txt) | PyTorch 2.6.0, CUDA 12.4. The main NT and AgroNT tasks share this environment |
| `comparisons` | Core plus [four comparison packages](../requirements-comparisons.txt) | LightGBM, XGBoost, PyRanges and enformer-pytorch 0.8.11 |
| `interpretation` | Core plus [pysam](../requirements-interpretation.txt) | Additional annotation reader for the archived crayfish path |
| `combined` | Core and both additions | The independent packaging check used this installation |
| `plantcad2` | Core and isolated compiled wheels | CUDA 12.4, mamba-ssm 2.2.6.post3, causal-conv1d 1.7.0 with the archived CUDA and torch build |
| `caduceus` | Core and the compiled Mamba layer in a separate interpreter | PyTorch 2.6.0, CUDA 12.6, mamba-ssm 2.2.5 |

## Check the records

```sh
python -m seqnetexpr.environment --records-only
```

The [72 main versions](../environments/main-linux-cu124.txt) and [91 combined versions](../environments/extra-linux-cu124.txt) come from the independent Linux preparation check. They record installed distributions, including pip and indirect dependencies. They are separate snapshots of the same staged environment. They do not lock wheel hashes, drivers, operating system libraries or compiled extension build options. Do not install the CUDA 12.4 snapshot into the CUDA 12.6 environment. The [direct requirements](../requirements-research.txt) retain the original package pins and the notes about additional PyG wheels in the historical environment.

## Set up one experiment environment

Start with the [main installation](reproduction.md#prepare-an-isolated-linux-environment). To select all comparison and interpretation packages in that environment, run the following after installing torch and the core requirements.

```sh
python -m pip install -r requirements-comparisons.txt -r requirements-interpretation.txt
python -m pip check
python -m seqnetexpr.environment --profile combined --binary
```

The default version check compares the required public package versions, ignoring wheel suffixes such as `+cu124`. With `--binary`, it also checks the torch CUDA build and, for specialist profiles, imports the requested compiled extensions. It does not allocate a tensor on a GPU. Use `--profile main --snapshot` or `--profile combined --snapshot` to compare indirect package versions as well. These optional diagnostics flag differences for review. They do not certify numerical equivalence.

## Separate extraction runtimes

Follow the [PlantCAD2 installation](cache_replay.md#plantcad2-runtime) before the first command. The launcher sets the runtime path only for that encoder. Execute the second command in a separate Caduceus interpreter with the [archived binary stack](cache_replay.md#plantgfm-and-caduceus-ph).

```sh
PYTHONPATH=../study/operations/plantcad2_runtime python -m seqnetexpr.environment --profile plantcad2 --binary
python -m seqnetexpr.environment --profile caduceus --binary
```

PlantGFM used the regular CUDA 12.4 runtime. The provider code and model files must be installed at the paths set by the weight installer. Return to the corresponding main or comparison environment for fitting. Keep any scan-backend change separate from historical comparisons.
