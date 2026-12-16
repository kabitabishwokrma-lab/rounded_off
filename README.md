# Rounded Off

**Investigating Western-Centric Bias in AI Music Generation Through the Representation of Nepali Folk Music**

Rounded Off studies how MusicGen-medium represents **madal, basuri and sarangi**, and whether detailed prompts and LoRA adaptation improve their representation. It uses eight Jupyter notebooks and a Streamlit app.

**The project report and other academic documents are submitted separately by the project author.**

## Overview

| Setting | Value |
| --- | --- |
| Base model | `facebook/musicgen-medium` |
| Western comparison categories | Snare drum, Western concert flute and violin |
| Prompts and seeds | P1/P2; seeds 1000–1004 |
| Generated clips | 60 baseline and 30 adapted |
| Audio format | 20 seconds, mono, 32 kHz |
| Reference target | 3 training and 2 held-out clips per Nepali instrument |
| LoRA | Rank 8, alpha 16, 3 epochs, 2-second training crops |

## Project structure

```text
rounded-off/
  README.md
  requirements.txt
  .gitignore
  app/
    streamlit_app.py
    utils.py
    generation.py
  config/
    experiment.yaml
    models.yaml
    prompts.yaml
    runtime.yaml
  notebooks/
  data/
    raw/
      madal/
      basuri/
      sarangi/
    processed/
      train/
      evaluation/
    metadata/
  checkpoints/
    lora_adapter/
  listening/
    study_pairs.csv
    responses/
      .assignments/
  outputs/
    baseline/
    adapted/
    training/
    evaluation/
    analysis/
    figures/
    demo/
    provenance/
```

### Directory and file descriptions

| Folder or file | Description |
| --- | --- |
| `README.md` | Project overview, installation instructions and reproduction guide. |
| `requirements.txt` | Python packages required to execute the notebooks and application. |
| `.gitignore` | Excludes virtual environments, caches, restricted recordings and other files unsuitable for GitHub. |
| `app/` | Contains the Streamlit application and supporting Python modules. |
| `app/streamlit_app.py` | Main application interface for audio exploration, generation, listening studies and results. |
| `app/utils.py` | Supporting utility functions used by the application. |
| `app/generation.py` | Handles model loading and audio generation using MusicGen and the LoRA adapter. |
| `config/experiment.yaml` | Defines experimental settings, training parameters, random seeds and study settings. |
| `config/models.yaml` | Stores model identifiers and revisions used in the experiment. |
| `config/prompts.yaml` | Contains generation prompts and evaluation captions for each instrument. |
| `config/runtime.yaml` | Contains runtime and computational environment settings. |
| `notebooks/` | Contains eight Jupyter notebooks covering reference preparation, generation, training, evaluation and listening study analysis. |
| `data/raw/` | Original authorised recordings of madal, basuri and sarangi. |
| `data/processed/train/` | Prepared audio clips used for LoRA training. |
| `data/processed/evaluation/` | Held-out reference clips used for evaluation. |
| `data/metadata/` | Source information, recording permissions and dataset manifests. |
| `checkpoints/lora_adapter/` | Trained LoRA adapter weights, configuration and training metadata. |
| `listening/study_pairs.csv` | Actual matched audio pairs selected for the listening study. |
| `listening/responses/` | Participant response records and calculated participant averages. |
| `listening/responses/.assignments/` | Participant-specific pair order and A/B audio assignments. |

### Output directories

| Directory | Contents |
| --- | --- |
| `outputs/baseline/` | Audio clips generated using the original MusicGen-medium model. |
| `outputs/adapted/` | Audio clips generated using the trained LoRA adapter. |
| `outputs/training/` | Training logs, loss values and resumable training state. |
| `outputs/evaluation/` | CLAP scores, acoustic features and reference-distance measurements. |
| `outputs/analysis/` | Statistical comparisons, summary tables and listening study results. |
| `outputs/figures/` | Figures and charts produced during analysis. |
| `outputs/demo/` | Audio generated interactively through the Streamlit application. |
| `outputs/provenance/` | Model, configuration and execution information supporting reproducibility. |

The data, checkpoint and output directories are populated when their corresponding notebooks or application functions are executed.

### Data and output availability

Reference recordings, model weights and large audio outputs are excluded from GitHub due to file size and copyright restrictions. Users can supply their own authorised recordings and reproduce the experimental workflow by running the notebooks in sequence.

Processed audio, trained adapters, evaluation results and figures are generated during execution. The original permitted project files and experimental outputs are supplied separately to the supervisor.

## Installation

Use **64-bit Python 3.12 or 3.11** and one environment for both notebooks and Streamlit. Run commands from the repository root. Skip environment creation if `.venv312` already exists with a supported Python version.

### macOS

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name rounded-off --display-name "Python (Rounded Off)"
python -m notebook
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
.\.venv312\Scripts\python.exe -m ipykernel install --user --name rounded-off --display-name "Python (Rounded Off)"
.\.venv312\Scripts\python.exe -m notebook
```

Choose **Python (Rounded Off)** in Jupyter. For Python 3.11, select that version when creating the environment.

MusicGen automatically uses available MPS on macOS, CUDA on Windows/Linux, or CPU otherwise. On MPS, waveform decoding runs on CPU. CLAP evaluation uses CPU on macOS. Initial research model loading downloads the configured weights; later runs reuse the cache. MusicGen-medium requires substantial memory.

## Reference recordings

Place authorised recordings in `data/raw/madal/`, `data/raw/basuri/` and `data/raw/sarangi/`. Complete `data/metadata/sources.csv` before running notebook 01.

Use `dataset_split` for `train` or `evaluation`; `split` contains timestamp notes. Document the recording's licence or consent and allowed uses. Matching source URLs share a source group; optional `source_group` joins related recordings with different URLs.

Keep each performance entirely within one split. Basuri files 1 and 5 share a source and remain in training. Notebook 01 previews 20-second candidates, supports manual rejection, and saves mono 32 kHz clips and their manifests.

## Notebook sequence

Run each notebook from top to bottom with the selected kernel.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 01 | [Prepare references](notebooks/01_prepare_references.ipynb) | Review recordings and create training/evaluation clips. |
| 02 | [Generate baseline](notebooks/02_generate_baseline.ipynb) | Generate 60 baseline conditions and save their logs. |
| 03 | [Train LoRA](notebooks/03_train_lora.ipynb) | Train and save the decoder adapter. |
| 04 | [Generate adapted](notebooks/04_generate_adapted.ipynb) | Generate 30 matched Nepali conditions. |
| 05 | [Evaluate audio](notebooks/05_evaluate_audio.ipynb) | Calculate CLAP scores, acoustic features and reference distances. |
| 06 | [Analyse and plot](notebooks/06_analyse_and_plot.ipynb) | Save comparison summaries and figures. |
| 07 | [Prepare listening study](notebooks/07_prepare_listening_study.ipynb) | Select nine matched listening pairs without using evaluation scores. |
| 08 | [Analyse listener feedback](notebooks/08_analyse_listener_feedback.ipynb) | Summarise submitted ratings after collection closes. |

Use the existing authorised listening study responses when reproducing Notebook 08. Any new data collection must follow applicable research ethics requirements.

Summary tables are saved in `outputs/analysis/` and figures in `outputs/figures/`. Shut down completed notebook kernels to release memory.

## Streamlit app

From the activated environment on macOS:

```bash
python -m streamlit run app/streamlit_app.py
```

On Windows:

```powershell
.\.venv312\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open **http://localhost:8501**. Stop the app with Ctrl+C.

| Section | Function |
| --- | --- |
| Home | Project overview and available clip counts. |
| Explore audio | Playback of generated and reference clips. |
| Generate audio | Prompt-based generation using the trained adapter, with WAV download. |
| Blind listening study | Consent, A/B playback and ratings. |
| Results | Saved tables and figures. |

Generate audio uses the cached base model and trained adapter. It accepts a prompt and seed and saves 20-second WAVs and settings under `outputs/demo/`. These clips are excluded from the research comparisons. The app does not download missing model weights.

## Listening protocol

After approval and notebook 07, set the `study` fields in `config/experiment.yaml`:

| State | `approved` | `enabled` | `collection_complete` |
| --- | --- | --- | --- |
| Open | `true` | `true` | `false` |
| Closed | `true` | `false` | `true` |

Only the blind study is shown while collection is open.

1. Participants read the information, consent and indicate familiarity.
2. They receive a study code or enter an existing code to resume.
3. They listen to nine randomised A/B pairs, three per instrument.
4. They rate each clip's recognisability from **1–5**, choose **A/B/unsure**, and submit each pair.

Familiarity ratings and optional comments are also recorded. Participation is voluntary; use the approved information, withdrawal period and data-management arrangements supplied separately by the project author.

Ratings are saved in `listening/responses/`; A/B mappings are in `.assignments/` inside that folder. Back up both together. An assignment file indicates a start, not a completed response. Five participants completing all nine pairs give **45 pair ratings**.

Close collection before running notebook 08. It averages ratings within participant and instrument and produces aggregate summaries. Closing collection also restores the app's other sections.

## Reproducibility and continuation

Keep the same requirements, configuration, prompts, seeds, model revisions, input recordings and source-separated manifests. Model revisions are in `config/models.yaml`; experiment settings are in `config/experiment.yaml`.

Generation skips matching completed clips, training resumes saved optimiser steps, and evaluation reuses compatible caches. Preserve existing outputs when continuing. Use the same execution environment for paired generation; exact results can differ across hardware. Recreate the virtual environment when moving between operating systems.

## Data dictionary

| File or group | Main contents |
| --- | --- |
| `data/metadata/sources.csv` | `filename`, `source_url`, timestamp `split`, `dataset_split`, `license_or_consent`, `allowed_use`; optional `source_group`. |
| `clips.csv`, `train.csv`, `evaluation.csv` | Clip/source IDs, source group, instrument, dataset split, path, start/end seconds, duration, sample rate, hash and caption. |
| `planned_conditions.csv`, `generation_log.csv` | Condition, instrument, prompt, seed, output path, model/settings, status and file hash. |
| `checkpoints/lora_adapter/` | Adapter weights, configuration and training metadata. |
| `outputs/training/` | Training inputs, loss logs and resumable state. |
| `outputs/evaluation/` | CLAP scores, acoustic features, reference distances and metric metadata. |
| `outputs/analysis/` | Paired comparisons, matched points and listener summaries. |
| `listening/study_pairs.csv` | Selected pair IDs, instruments and baseline/adapted clip paths. |
| `listening/responses/` | Submitted ratings, consent, participant codes, A/B assignments and participant averages. |
| `outputs/demo/` | Interactive WAVs and their prompts, seeds and settings. |

Paths are repository-relative. Times are in seconds; empty numeric values indicate unavailable measurements. Source groups identify related recordings, while clip IDs identify individual segments.
