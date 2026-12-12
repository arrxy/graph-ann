# graph-ann

## Week 3: graphs and traces (`week3_graphs_traces.ipynb`)

Builds Vamana (DiskANN `cpp_main`, in-memory) and NSG (efanna NN-Descent kNN graph + NSG reference code) on SIFT1M next to the week-1 HNSW index, runs a shared instrumented best-first traversal (`src/gtrace.cpp`, pybind11) over all three, and writes:

- `indexes/week3_csr/sift_{hnsw,vamana,nsg}.npz` CSR graphs (+ `.json` build metadata)
- `traces/week3/sift/{graph}/k{k}/{split}.npz` checkpoint traces (24 features every 128 base-layer evals, `n_hit`, exact discovery times `disc`), `.json` metadata alongside
- `traces/week3/sift/{graph}/fixed_width/{split}.npz` per-query fixed-width sweeps
- `results/week3/` tables and 300-dpi PNG + PDF figures

The notebook is generated: edit `src/` or `tools/build_week3_notebook.py`, then run `python tools/build_week3_notebook.py`. Local tests: `python tests/test_gtrace.py --bins DIR` (DIR holds the three builder binaries).

## Hugging Face release

The week-4 stopping models (weights, configs, frozen thresholds) are published at
<https://huggingface.co/ar10067/graph-ann-learned-stopping>. `hf/README.md` is the model card, `hf/modeling.py`
loads the PyTorch models, and `tools/publish_hf.py` uploads from Drive (run it in Colab after mounting Drive and
`huggingface_hub.notebook_login()`; add `--dry-run` to list the files first). Prediction arrays are not uploaded.
