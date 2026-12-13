# Learned Early Stopping for Graph ANN Search

Graph indexes such as HNSW, Vamana and NSG search every query with the same beam width, although some queries
need far less work than others. This project asks whether a small learned model, consulted during the search, can
decide **when to stop** each query and save work at the same recall.

It is the course project for NYU CS-GY 6913 (Web Search Engines) and has two parts:

1. **Replication** of Li et al., *Improving Approximate Nearest Neighbor Search through Learned Adaptive Early
   Termination* (SIGMOD 2020), on GIST1M with the authors' own index and code.
2. **Extension** to three graphs (HNSW, Vamana, NSG) on SIFT1M at top-100, with a stopping rule that predicts the
   *future gain* of continuing the search. A Transformer teacher is distilled into a 1,362-parameter MLP that runs
   in C++ in about 1.1 µs per call.

📄 **Report:** [`report/main.pdf`](report/main.pdf) &nbsp;·&nbsp;
🤗 **Model weights:** [ar10067/graph-ann-learned-stopping](https://huggingface.co/ar10067/graph-ann-learned-stopping)

## Key results

Every number below comes from the CSV files in [`results/`](results/) and matches the report.

**The Li et al. replication works.** On the official 1,000 GIST1M queries, learned early termination cuts mean
single-query latency by **23% at recall@1 0.95 and 33% at 0.99** (paper: 18% and 43%). The fixed `efSearch`
values reaching each target and the released model's tuned multipliers are identical to the authors' scripts.
Under a stricter held-out protocol (tuned on calibration queries, run once on test) the cuts are 19% and 25%.
At 0.999 the speedup is 62%, but only 8% fewer distance evaluations: most of it comes from Faiss's linear-time
candidate queue at very large `efSearch`, not from stopping earlier. Details: [`results/week2/`](results/week2/README.md).

<p align="center">
  <img src="results/week2/gist_hnsw_latency_vs_recall.png" width="560" alt="GIST1M HNSW latency at recall@1 targets: fixed efSearch vs learned termination, with the paper's numbers dotted">
</p>

**At top-100 on SIFT1M, learned stopping saves a little work, and not yet any time.**

- At a matched recall@100 of 0.99, the future-gain rules use **5–9% fewer distance evaluations** than a fixed-width
  beam (8% HNSW, 5% Vamana, 9% NSG), and are within 7–9% of a per-query oracle. The headroom is small.
- Bigger savings at the 0.95 target (up to 42% on Vamana) are mostly an artifact of the fixed beam's floor
  `L ≥ k`, which makes it overshoot to 0.98–0.99 recall.
- **Distillation gives no measurable gain.** The distilled and label-only MLPs have the same error, work and
  latency. Transformer, MLP and LightGBM future-gain models are all within 1–3% of each other.
- **The original top-1 budget is the weakest learned rule at top-100**: up to 1.9× the work of a fixed beam.
  Retargeting the same model to a top-100 label fixes most of that.
- **Models transfer across graphs; thresholds do not.** A model trained on two graphs works on the third once its
  threshold is recalibrated on a few thousand of that graph's queries, at 0–4% more work than an in-domain model.
- **Live CPU latency is not faster yet.** In our C++ traversal the MLP rule ran at 0.56–0.83× the speed of fixed
  width, and 0.70–1.06× with a leaner feature observer: tracking features costs more per evaluation than the
  evaluations saved.

<p align="center">
  <img src="docs/img/frontier_k100.png" width="900" alt="SIFT1M k=100 recall@100 against distance evaluations for each stopping rule on HNSW, Vamana and NSG">
</p>

**On GIST1M (960-d), learned stopping does give a wall-clock speedup, and it grows as k shrinks.** Repeating weeks 3–5
on GIST1M for all three graphs, the distilled MLP rule is **1.06–1.43× faster than fixed width at matched recall at
k = 1**, 1.00–1.12× at k = 10 and at break-even (0.90–1.03×) at k = 100; at k = 1 and 10 non-learned stopping rules
reach at most 1.10×. Without the two beam-width features the rule also works inside a bounded beam. Details:
[`results/week5_gist/`](results/week5_gist/README.md) and report Section 7.

## Repository layout

| Path | What it is |
|---|---|
| [`graph_ann.ipynb`](graph_ann.ipynb) | Week 1: data download, query splits, exact ground truth, Li et al. Faiss fork build, SIFT1M HNSW baseline |
| [`week2_li_replication.ipynb`](week2_li_replication.ipynb) | Week 2: Li et al. replication on GIST1M HNSW |
| [`week3_graphs_traces.ipynb`](week3_graphs_traces.ipynb) | Week 3: Vamana and NSG builds, shared instrumented traversal, fixed-width baselines, checkpoint traces |
| [`week4_models.ipynb`](week4_models.ipynb) | Week 4: Transformer teacher, MLP students, LightGBM baselines, threshold calibration |
| [`week5_evaluation.ipynb`](week5_evaluation.ipynb) | Week 5: held-out evaluation, cross-graph transfer, oracle gap, live CPU latency |
| [`src/`](src/) | C++ traversal (`gtrace.cpp`, pybind11), C++ MLP inference (`mlp_student.hpp`, `mlp_bench.cpp`), graph I/O |
| [`annlib/`](annlib/) | Python helpers for reading traces |
| [`results/`](results/) | Every table (CSV/JSON) and figure (PNG + PDF) the notebooks produced, by week |
| [`report/`](report/) | LaTeX report, `make_assets.py` (builds its tables from `results/`), compiled `main.pdf` |
| [`hf/`](hf/), [`tools/publish_hf.py`](tools/publish_hf.py) | Hugging Face model card, PyTorch loaders and upload script |
| [`docs/`](docs/) | Trace format ([`trace_schema.md`](docs/trace_schema.md)) and week-4 model outputs ([`week4_models.md`](docs/week4_models.md)) |
| [`tests/`](tests/) | Tests for the traversal and the trace reader |

## Running the notebooks

Everything runs on Google Colab and keeps its data, indexes, traces and models in Google Drive under
`MyDrive/ann_project/`. Each notebook is idempotent: a stage skips itself when its outputs are already on Drive,
so **Runtime → Run all** is always safe and an interrupted run resumes where it stopped.

The **first code cell only mounts Google Drive**. Run it, approve the sign-in prompt, then run the rest.
Run the notebooks in order, since each reads what the previous ones wrote.

| Notebook | Open | Runtime | Notes |
|---|---|---|---|
| Week 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrxy/graph-ann/blob/main/graph_ann.ipynb) | T4 GPU for ground truth, CPU High-RAM for the HNSW build | Downloads SIFT1M and GIST1M (~30 min first time) |
| Week 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrxy/graph-ann/blob/main/week2_li_replication.ipynb) | CPU High-RAM | Uses the Faiss 1.5.2 fork built in week 1 and the authors' GIST1M index |
| Week 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrxy/graph-ann/blob/main/week3_graphs_traces.ipynb) | CPU High-RAM | Builds Vamana and NSG, writes traces for every split and graph |
| Week 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrxy/graph-ann/blob/main/week4_models.ipynb) | T4 GPU (High-RAM for transfer) | Trains with batch 2048 and lr 3e-3. Pooled models take ~2.5–4 h; `RUN_TRANSFER = True` adds ~8–12 h |
| Week 5 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrxy/graph-ann/blob/main/week5_evaluation.ipynb) | CPU High-RAM | Compiles the live-timing extension; no GPU needed |

### GIST1M run (weeks 3 to 5)

[`gist_run.ipynb`](gist_run.ipynb) repeats weeks 3 to 5 on GIST1M (HNSW, Vamana, NSG; k = 1, 10, 100; plus a k = 100
model without the two beam-width features). It runs the same notebooks with papermill, switched by the environment
variables `ANN_DS=gist`, `ANN_K` and `ANN_FEATURES`; GIST1M outputs carry a `gist_` prefix in `results/week3/` and
`results/week4/` and go to `results/week5_gist/` and `results/week5_gist_nobeam/`.

- **Colab:** GPU High-RAM runtime, run the Drive cell, then Run all. Needs the week-1 GIST1M files and the week-2 index on Drive.
- **Lambda Cloud (or any Ubuntu GPU box, no Drive):** `git clone -b gist1m-learned-stopping https://github.com/arrxy/graph-ann && cd graph-ann && bash tools/lambda_gist.sh`.
  [`tools/prepare_gist_data.py`](tools/prepare_gist_data.py) recreates the week-1 GIST1M data, splits and ground truth
  with the week-1 recipe and downloads Li et al.'s HNSW index, then the driver runs everything into `~/ann_project`.

Outside Colab, each notebook uses `$ANN_ROOT` instead of Drive, and the `W3_SMOKE=1`, `W4_SMOKE=1` and
`W5_SMOKE=1` switches run it end to end on small synthetic data.

The week-3 notebook is generated: edit `src/` or `tools/build_week3_notebook.py`, then run
`python tools/build_week3_notebook.py`. Local traversal tests: `python tests/test_gtrace.py --bins DIR`, where `DIR`
holds the three graph builder binaries.

### Rebuilding the report

```bash
pip install pandas matplotlib
python report/make_assets.py           # tables and the frontier figure, from results/
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Pretrained models

The week-4 stopping models (Transformer teacher, distilled and supervised MLPs with their C++ `mlp.bin` exports,
LightGBM models, feature normalisation and the frozen calibration thresholds) are on Hugging Face at
[ar10067/graph-ann-learned-stopping](https://huggingface.co/ar10067/graph-ann-learned-stopping).
[`hf/modeling.py`](hf/modeling.py) loads the PyTorch models. To re-upload from Drive, run
`python tools/publish_hf.py --dry-run` in Colab after mounting Drive and `huggingface_hub.notebook_login()`, then
without `--dry-run`. Prediction arrays are not uploaded.

## Limitations

- Cross-graph transfer and the oracle analysis are **SIFT1M only**; the GIST1M rerun trained pooled models and used a rebuilt HNSW index.
- **One seed (17).** On SIFT1M learned models exist for k = 100 only; GIST1M has k = 1, 10 and 100.
- Calibrated learned rules land **up to 0.0011 below** their mean-recall targets on test, which counts as a miss
  under the pre-registered rule.
- Work, oracle and transfer results **replay rules on traces**. Replay matches live search for the wide beam, but a
  model trained on wide-beam features stops too early inside a narrow beam (the hybrid rule misses 0.95).
- Distance Adaptive Beam Search was planned but not implemented, and LightGBM rules were evaluated by replay only.
- All timing ran on **shared Colab VMs**. Absolute times vary up to 15% between sessions, so only within-run ratios
  are compared.

See the report's discussion section for deviations from the proposal and future work.

## Citation

This project replicates and extends:

```bibtex
@inproceedings{li2020learned,
  author    = {Conglong Li and Minjia Zhang and David G. Andersen and Yuxiong He},
  title     = {Improving Approximate Nearest Neighbor Search through Learned Adaptive Early Termination},
  booktitle = {Proceedings of the 2020 ACM SIGMOD International Conference on Management of Data},
  pages     = {2539--2554},
  year      = {2020}
}
```

Their code is at [efficient/faiss-learned-termination](https://github.com/efficient/faiss-learned-termination).
The SIFT1M and GIST1M datasets are from the [TexMex corpus](http://corpus-texmex.irisa.fr/) (Jégou et al., 2011).

## License

[MIT](LICENSE), the same license as the Hugging Face model release.
