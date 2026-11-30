# RefCC

Reference-Guided Contextual Correction (RefCC) learns node representations by predicting masked attributes. The attribute encoder produces the reference, and polynomial propagation supplies a correction. The frozen classifier uses their concatenation.

## Installation and data

Use Python 3.12. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python prepare_data.py
```

For GPU training install a [CUDA build of PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/). The CPU evaluator uses PyTorch 2.8.0, NumPy 2.2.6 and SciPy 1.15.3. The preparation command downloads six public datasets and their ten fixed splits. See [the data guide](data/README.md).

## Train and evaluate

```sh
python train.py --dataset cora --seed 2 --device cuda
python evaluate.py results/runs/refcc/cora/2
```

Run seeds 2, 3 and 4. The frozen evaluator fits on the training portion of each split, selects regularization using validation accuracy with ties resolved in favor of the larger coefficient, and then scores test accuracy and macro-F1.

```sh
python -m experiments.summarize results/runs/refcc/cora/2/evaluation-standard.json results/runs/refcc/cora/3/evaluation-standard.json results/runs/refcc/cora/4/evaluation-standard.json --output results/cora-refcc.json
```

For a short CPU check, use `--device cpu --smoke-steps 1` in training and `--smoke-split 0` with `evaluate.py results/smoke/refcc/cora/2`. Smoke outputs are marked separately.

## Ablations and baselines

The same training entry accepts `--variant` with `direct_fusion`, `no_propagation`, `fixed_propagation`, `linear_decoder`, `no_remask`, `no_latent`, `gamma_0` or `gamma_1`. Evaluate their run directories with `evaluate.py`. For matched fixed-routing experiments, pass `--anchor-checkpoint results/runs/refcc/cora/2/checkpoint.pt` to reuse the attribute initialization.

[BASELINES.md](BASELINES.md) describes the nine methods, their dependencies and frozen evaluation protocols. Experiment settings are under `configs/`.

## Mechanism analyses

After training RefCC or Direct Fusion, use the generated checkpoints or branch tensors. The reconstruction analysis pools paired masked reconstruction errors by validation node. The representation analysis fits ridge classifiers on each training partition and scores its validation partition.

```sh
python -m experiments.reconstruction results/runs/refcc/cora/2 results/runs/refcc/cora/3 results/runs/refcc/cora/4 --output results/reconstruction-cora.json
python -m experiments.representation results/runs/refcc/cora/2 --output results/representation-cora-seed2.json
```

Third-party notices are in `licenses/`. Licensing for the original RefCC code is pending maintainer confirmation.
