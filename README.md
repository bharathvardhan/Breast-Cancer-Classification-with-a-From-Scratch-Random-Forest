# Breast Cancer Classification with a From-Scratch Random Forest

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

Binary classification on the **Wisconsin breast prognostic** dataset using a **random forest** built without high-level ML libraries: **entropy**, **information gain**, **decision trees** with depth limits, **bootstrap aggregation**, and **out-of-bag (OOB)** voting for evaluation.

## Languages & tools

| Category | Stack |
|:---|:---|
| **Language** | **Python** 3.7+ |
| **Notebook** | **Jupyter** (`.ipynb` workflow) |
| **Core libraries** | **`csv`**, **`numpy`** (as allowed by the project imports) — **pandas is not used** |
| **Ideas implemented** | Entropy & information gain splits, recursive trees, random feature subsets at nodes, bootstrap samples, OOB majority vote |

## Dataset

- **`Wisconsin_breast_prognostic.csv`** — numeric features and a binary label column (malignant / benign).  
- Place the CSV next to the notebook or set the path in your run configuration so the notebook can open it.

## Project structure (concepts)

| Component | Role |
|-----------|------|
| **`Utility`** | Entropy, partitioning examples, information gain, best split search |
| **`DecisionTree`** | Train (`learn`) with information-gain splits and `max_depth`; classify new rows |
| **`RandomForest`** | Bootstrap per tree, fit trees, aggregate OOB predictions (and fallback when no OOB trees apply) |
| **Hyperparameters** | Forest size and random seed are exposed via small helper functions for reproducibility |

## Running

1. Open the main notebook in this directory.  
2. Run cells in order (or **Run All**).  
3. Working directory should be the folder that contains the CSV so file paths resolve.

## Implementation notes

- Uses **plain Python lists** for data where the specification requires it (avoid version drift from array libraries).  
- **Do not** add debugging `print` / `display` / `show` output in submissions if your grader rejects extra output.  
- Keep **`#export`** blocks and the provided import section intact if your environment depends on them.

## Files in this folder

| File | Role |
|------|------|
| Main notebook (`.ipynb`) | Implementation of trees and forest |
| `Wisconsin_breast_prognostic.csv` | Labeled examples for training and evaluation |
