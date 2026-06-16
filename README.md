# ITR

This repository contains an adapted implementation of **Initializing Then Refining (ITR)** for graph attribute imputation followed by downstream node classification.

The current workflow is configured for five DGL binary graph datasets:

- `tolokers`
- `reddit`
- `weibo`
- `questions`
- `yelp`

The downstream task is **MLP-only node classification**. Feature imputation quality metrics such as Recall/NDCG are no longer reported in the main workflow.

## Environment

The code has been checked with the existing local environment:

```powershell
E:\FISF\.conda-fisf\python.exe
```

Known working versions:

```text
Python 3.10.20
torch 2.3.0+cu121
dgl 2.2.1
CUDA 12.1
```

Required Python packages:

```text
torch
dgl
numpy
scipy
scikit-learn
networkx
tqdm
```

If using the existing environment, run commands with:

```powershell
E:\FISF\.conda-fisf\python.exe main.py --dataset tolokers
```

## Data Layout

Datasets are not tracked by git. Put the DGL graph files under:

```text
data/all_data/
```

Expected layout:

```text
data/all_data/tolokers
data/all_data/reddit
data/all_data/weibo
data/all_data/questions
data/all_data/yelp
```

Each DGL graph must contain these node fields:

```text
feature
label
train_masks
val_masks
test_masks
```

The default split is `split_id=0`.

## Run

From the repository root:

```powershell
cd E:\ITR\ITR
E:\FISF\.conda-fisf\python.exe main.py --dataset tolokers
```

Run another dataset:

```powershell
E:\FISF\.conda-fisf\python.exe main.py --dataset reddit
```

Common options:

```text
--dataset         Dataset name. One of tolokers, reddit, weibo, questions, yelp.
--data_root       Dataset directory. Default: data/all_data
--split_id        Dataset split column. Default: 0
--seed            Random seed. Default: 0
--missing_ratio   Node attribute masking ratio. Default: 0.995
--epoch           ITR training epochs. Default for DGL datasets: 250
--hidden1         First hidden dimension. Default for DGL datasets: 512
--hidden2         Second hidden dimension and MLP hidden size. Default: 64
--lr              Learning rate. Default: 0.001
--weight_decay    Weight decay. Default: 5e-4
--cuda            Use CUDA when available.
```

Example with explicit split and seed:

```powershell
E:\FISF\.conda-fisf\python.exe main.py --dataset weibo --split_id 0 --seed 0 --missing_ratio 0.995
```

## Current Masking Logic

For DGL datasets, the code first reads the dataset-provided classification split:

```text
train_masks[:, split_id]
val_masks[:, split_id]
test_masks[:, split_id]
```

Then it applies attribute masking over the whole graph by randomly keeping only:

```text
1 - missing_ratio
```

of nodes as observed-feature nodes. With the default `missing_ratio=0.995`, about `0.5%` of nodes keep their full attributes and about `99.5%` of nodes are treated as attribute-missing nodes.

The random selection is controlled by `--seed`.

## Downstream Evaluation

After ITR generates features for masked nodes, the completed feature matrix is evaluated with an MLP classifier only.

Reported metrics:

```text
AUC
PR-AUC
Macro-F1
GMean
Fraud-F1
Fraud-Precision
Fraud-Recall
```

The classification threshold is selected internally on the validation split by GMean, then applied to the test split. The threshold itself is not printed as a final metric.

## Outputs

Runtime outputs are written under:

```text
model/
features/
data/<dataset>/
```

These are generated artifacts and should not be committed unless explicitly needed.

## Notes

Large datasets such as `questions` and `yelp` can still be memory-intensive because parts of the original ITR implementation use dense `N x N` operations. Data loading and split handling support these datasets, but full training may require additional sparse-memory optimization.

## Original Paper

This project is based on:

```text
Initializing Then Refining: A Simple Graph Attribute Imputation Network
IJCAI 2022
```

Please cite the original paper if you use this code for research.
