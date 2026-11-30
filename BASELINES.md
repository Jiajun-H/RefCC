# External baselines

Use a separate Linux x86-64 environment with Python 3.11, CUDA 11.8, PyTorch 2.2.2 and DGL 2.2.1. Use the main RefCC environment for CPU evaluation.

```sh
conda create -n refcc-baselines python=3.11 pip
conda activate refcc-baselines
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118
conda install -c dglteam/label/th22_cu118 -c conda-forge dgl=2.2.1
python -m pip install torch-scatter==2.1.2+pt22cu118 torch-sparse==0.6.18+pt22cu118 -f https://data.pyg.org/whl/torch-2.2.0+cu118.html
python -m pip install -r requirements-baselines.txt
```

Prepare data with `python prepare_data.py` in the main environment. For author-supplied baselines use `python -m baselines.fetch METHOD`. The downloader verifies the pinned files and prepares a local training adapter where the author runner couples pretraining to downstream evaluation.

```sh
python -m baselines.train --method GRACE --dataset cora --seed 2 --device cuda
# In the main RefCC environment
python evaluate.py results/classification/baselines/GRACE/cora/2
```

| Method | Source | Distribution |
| --- | --- | --- |
| BGRL | [nerdslab/bgrl](https://github.com/nerdslab/bgrl) | Apache-2.0, bundled |
| CCA-SSG | [hengruizhang98/CCA-SSG](https://github.com/hengruizhang98/CCA-SSG) | Apache-2.0, bundled |
| GRACE | [CRIPAC-DIG/GRACE](https://github.com/CRIPAC-DIG/GRACE) | Apache-2.0, bundled |
| GraphMAE | [THUDM/GraphMAE](https://github.com/THUDM/GraphMAE) | MIT, bundled |
| GraphMAE2 | [THUDM/GraphMAE2](https://github.com/THUDM/GraphMAE2) | MIT, bundled |
| DGMAE | [zhengziyu77/DGMAE](https://github.com/zhengziyu77/DGMAE) | Fetch from author |
| GraphACL | [tengxiao1/GraphACL](https://github.com/tengxiao1/GraphACL) | Fetch from author |
| HLCL | [BigML-CS-UCLA/HLCL](https://github.com/BigML-CS-UCLA/HLCL) | Fetch from author |
| PolyGCL | [ChenJY-Count/PolyGCL](https://github.com/ChenJY-Count/PolyGCL) | Fetch from author |

See `configs/upstreams.json` for revisions and hashes. Consult the authors' terms for upstream-only dependencies.

## Frozen evaluation protocols

All protocols use the same train-only feature transform, seven regularization candidates and convergence rule. L-BFGS-B runs first. Its Newton-CG fallback uses analytic Hessian-vector products (HVPs), a 10,000 function-call limit, a gradient norm limit of 0.0001, and finite-parameter, finite-objective and uniform-class objective checks.

- `standard` caps fallback HVP calls at 10,000.
- `R` keeps that budget and accepts the current outer iterate at the boundary only when it already meets the same convergence checks.
- `E` raises the fallback cap to 50,000 HVPs and checks the same acceptance conditions at each 10,000-call boundary.

The evaluator selects the protocol by method, dataset and seed from `configs/evaluation.json` and records it in the output. Use `--protocol` to explicitly select a protocol for a separate run.
