# NLP Project III: Summarizing a Complete Novel with Map-Reduce

A local LLM with an 8k context window summarizes the Turkish novel
*Kürk Mantolu Madonna* (about 88,000 tokens). The novel is split into chunks by parts and paragraphs, every chunk
is summarized (Map), and the chunk summaries are merged into one final summary (Reduce).

| File | Content |
|---|---|
| `Project3.ipynb` | walkthrough, live tests and results |
| `pipeline.py` | token counting, chunking, Map, Reduce, baseline, ROUGE, fact and faithfulness checks |
| `run_experiments.py` | all experiments |
| `prepare_data.py` | extracts the text from the PDF and downloads the reference summary |
| `NLP_Project_3_Report.pdf` | technical report |
| `results/` | scores and generated summaries |
| `results/first_run/` | first run with a limit of 1600 tokens for the final summary, which cut off several summaries |

## Settings

| Setting | Value |
|---|---|
| Model | `gemma3:4b-it-q4_K_M` (4-bit, Q4_K_M) |
| `num_ctx` | 8192 (the model allows 131072, but that needs much more memory and time) |
| temperature / seed | 0 / 42 |
| chunk size | at most 4000 tokens, never across two parts of the novel |

The Ollama version and the hardware are in `results/results.json` and `results/system.txt`.

## Main result

| | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | key facts found |
|---|---|---|---|---|
| Map-Reduce | 24.1 | 3.4 | 9.2 | 13 of 15 |
| Baseline (first 5,571 tokens) | 20.4 | 1.8 | 11.8 | 1 of 15 |

All runs are in `results/tables.md`.

## Run

Put the PDF of the novel (file name containing "Madonna") into this folder.
Windows: double-click `run_all.bat`. On other systems:

```
pip install -r requirements.txt
ollama pull gemma3:4b-it-q4_K_M
ollama pull gemma3:1b-it-q4_K_M
python prepare_data.py
python run_experiments.py
```

Then open `Project3.ipynb`.

## Data

* Document: Sabahattin Ali, *Kürk Mantolu Madonna* (1943), Yapı Kredi Yayınları edition.
  The PDF and the extracted text are not in this repository: the edition contains material of the
  publisher, and the novel may still be protected in some countries.
* Reference: section "Konusu ve özeti" of the Turkish Wikipedia article *Kürk Mantolu Madonna*
  (https://tr.wikipedia.org/wiki/K%C3%BCrk_Mantolu_Madonna), CC BY-SA 4.0. The revision number is in `data/reference.json`.
