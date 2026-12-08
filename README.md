# MOCHEG local GPU labeling

Adds `text_evidence_label` to each mapped claim–paragraph table and exports a ZIP containing the full dataset. Images, lookup files, split paths and the original verdicts are retained. All inference runs on your machine. The first dataset and model downloads need internet.

## 1. Install

Extract this project and open a terminal in the folder containing run.py. Use Python 3.12. Create a virtual environment with `python -m venv .venv`. On macOS or Linux activate it with `source .venv/bin/activate`. In Windows PowerShell use `.\.venv\Scripts\Activate.ps1`.

Install the GPU build of PyTorch for your machine. For NVIDIA, choose your operating system, pip and the compatible CUDA build in the [PyTorch installer](https://pytorch.org/get-started/locally/). For an Apple Silicon Mac, install torch using `python -m pip install torch`. Then run:

```bash
python install.py
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())"
```

At least one GPU backend must print True. Qwen2.5-3B-Instruct loads in FP16. Allow roughly 6 GB for weights alone plus runtime memory for prompts and generation. Available memory and inference speed depend on the GPU and paragraph length.

## 2. Prepare the data

```bash
python run.py prepare
python run.py inspect
```

The default download is Barry-Menglong-Yao/mocheg, file mocheg_with_tweet_2023_03.tar.gz. Downloads are cached under runs/downloads and extracted into data/mocheg. If you already have that tarball, use `python run.py prepare --archive "/your/path/mocheg_with_tweet_2023_03.tar.gz"`. If you already extracted it, skip prepare and pass `--source "/your/dataset/folder"` to every subsequent command. Keep free disk space for the downloaded archive, extracted data, labeled tables, model cache and new ZIP. The ZIP stores media without recompressing it.

Inspect prints LABEL or COPY with relative paths. Check every intended train, validation and test table. Automatic matching uses the headers. For a missed or ambiguous table add its exact relative path and two column names to mapping.json. Example:

```json
{"train/Corpus2.csv": ["Claim", "Evidence"]}
```

Use your actual headers and repeat for every affected split. Use a value of [] to exclude an auto-detected table. Supported inputs include CSV, JSON arrays of objects, JSONL and Parquet. Each selected row must correspond to one claim and one evidence paragraph. For separate ID tables, join by the dataset's identifiers before labeling. Arrays of paragraphs or image-only rows require separate preparation or review.

## 3. Label and export

```bash
python run.py pilot
python run.py full
python run.py export
```

Pilot labels up to 20 rows per mapped table. Compare the pilot tables with runs/pilot/audit.csv. The model receives only the claim and paragraph. Inspect its decision and the quoted text before starting the full run.

| Label | Decision |
|---|---|
| Full Evidence | All essential facts are supported. |
| Partial Evidence | At least one essential fact is supported, others remain unresolved and none contradict. |
| Irrelevant Evidence | The passage has no bearing on an essential fact. |
| Conflicted Evidence | A fact about the same subject under the same conditions is directly contradicted. |

Inconclusive decisions, missing text, overlong inputs and invalid responses leave a blank cell with the reason in audit.csv. These are model-generated silver labels. No four-way accuracy has been established for this specific model and dataset.

Rerun the same command after an interruption. SQLite saves completed pair decisions. Repeated pairs and pilot examples reuse the cached result. Keep source files unchanged during processing. For another project or independent run, supply a separate --work directory on all commands.

The completed package is **runs/MOCHEG_complete_labeled.zip**. The audit CSV and per-table counts are in runs/full. Export requires a finished full run and verifies the source and labeled table hashes, then checks the ZIP for CRC errors. A pilot cannot produce a complete dataset ZIP. If GPU memory runs out, close other GPU jobs and retry on hardware with more available memory.
