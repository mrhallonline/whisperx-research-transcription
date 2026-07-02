# WhisperX Transcription + Diarization for Researchers

This repository helps qualitative researchers transcribe, diarize, and export audio or video files into research-friendly formats.

It includes two notebooks:

- [`1_whisperXTranscription4Researchers.ipynb`](1_whisperXTranscription4Researchers.ipynb) for general-language transcription with WhisperX
- [`2_ChineseTranscription4Researchers.ipynb`](2_ChineseTranscription4Researchers.ipynb) for Chinese audio with specialized ASR models and optional English translation

Both notebooks use an in-notebook control panel built with `ipywidgets`, so you do not need to edit Python code or rely on popup dialogs.

## What You Get

For each input file, the pipeline can produce:

- Sentence-level CSV with timestamps and speaker labels
- Plain text transcript
- JSON segment data
- WebVTT and SRT subtitle files
- Word-ready DOCX transcript
- Optional merged speaker-turn outputs
- A `run_manifest.json` file documenting settings and results

The Chinese notebook can also produce bilingual outputs with both `text_zh` and `text_en`.

![csv output example](image.png)

## Before You Start

You will need:

1. Git
2. Anaconda or Miniconda
3. `ffmpeg` on your PATH
4. A free Hugging Face account and token
5. Acceptance of the pyannote model terms on Hugging Face

Create a `.env` file in the project root:

```sh
HF_TOKEN="your-huggingface-token"
```

You must accept the terms for the pyannote diarization models before diarization will work.

## Install the Environment

### Option A: Conda environment file

```sh
conda env create -f environment.yml
conda activate whisperxtranscription-env
```

### Option B: Manual setup

```sh
conda create -n whisperxtranscription-env python=3.10
conda activate whisperxtranscription-env
```

Install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/).

Examples:

```sh
# NVIDIA GPU (CUDA 12.x)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Apple Silicon
pip install torch torchvision torchaudio
```

Then install the project dependencies:

```sh
pip install whisperx speechbrain ipykernel ipywidgets ipyfilechooser \
  charset-normalizer pandas nltk plotly matplotlib webvtt-py pypi-json srt \
  python-dotenv tqdm python-docx
```

For the Chinese notebook, also install:

```sh
pip install funasr modelscope transformers sentencepiece opencc-python-reimplemented
```

Register the kernel if needed:

```sh
python -m ipykernel install --user --name whisperxtranscription-env
```

## Platform Notes

### Windows / NVIDIA GPU

- Install the NVIDIA CUDA toolkit matching your PyTorch build if needed
- The notebook auto-detects CUDA and uses `float16` when available

### macOS / Apple Silicon

- WhisperX does not currently run on Apple MPS
- The notebook automatically falls back to CPU with `int8`
- Expect slower processing than on an NVIDIA GPU

## Notebook 1: General WhisperX Transcription

Open [`1_whisperXTranscription4Researchers.ipynb`](1_whisperXTranscription4Researchers.ipynb) and run the cells in order.

### Workflow

1. Run the setup cells
2. Use the control panel to choose:
   - Input folder containing audio/video files
   - Output folder for transcripts
   - Optional pseudonyms CSV
   - Model, language, task, output formats, and speaker count hints
3. Click **Check my setup**
4. Click **Run transcription**

The notebook will:

- Search subfolders recursively
- Reuse loaded models across the batch
- Skip files that already have outputs unless overwrite is enabled
- Continue processing even if one file fails
- Save a manifest describing the run

### Pseudonyms CSV

Optional CSV format:

```csv
name,pseudonym
Jane Doe,Participant A
Oak Clinic,Site 1
```

Replacement uses whole-word matching to avoid partial replacements such as `Ann` -> `Participant A` inside `Anniversary`.

## Notebook 2: Chinese Transcription

Open [`2_ChineseTranscription4Researchers.ipynb`](2_ChineseTranscription4Researchers.ipynb).

### Recommended engines

| Engine | Best for |
| --- | --- |
| FunASR Paraformer-large | Default choice; strong Mandarin accuracy and good speed |
| FunASR SenseVoice-Small | Fastest processing |
| Belle-whisper-large-v3-zh | WhisperX-style alignment when FunASR is not preferred |

### Bilingual workflow

When **Translate to English** is enabled, the notebook:

1. Transcribes Chinese speech
2. Diarizes speakers
3. Translates each segment locally with `facebook/nllb-200-distilled-600M`
4. Exports bilingual CSV/DOCX plus separate Chinese and English subtitle/text files

You can also convert between simplified and traditional Chinese using the script toggle.

### Advanced accuracy option

For maximum Mandarin accuracy on a strong GPU, see [FireRedASR2](https://github.com/FireRedTeam/FireRedASR2S). It is documented in the Chinese notebook but not included in the default widget panel because it requires a heavier install.

## Configuration

Last-used settings are saved in [`config.ini`](config.ini) and restored when you reopen a notebook.

Useful settings:

- `model`, `language`, `task`
- `batch_size`, `compute_type`
- `min_speakers`, `max_speakers`
- `merge_speaker_turns`, `overwrite_existing`
- Chinese engine and translation model settings

## Troubleshooting

### `HF_TOKEN is missing`

Create `.env` in the project root and add your token.

### `ffmpeg was not found`

Install ffmpeg and restart your terminal or IDE.

- macOS: `brew install ffmpeg`
- Windows: install ffmpeg and add it to PATH

### Apple Silicon is slow

This is expected when WhisperX falls back to CPU. Use a smaller model or run on an NVIDIA GPU if possible.

### Diarization fails with a model access error

Make sure your Hugging Face account has accepted the pyannote model terms and that your token has read access.

### FunASR model download fails

Install the Chinese extras:

```sh
pip install funasr modelscope
```

Then rerun **Check my setup**.

### Popups no longer appear

That is expected. Folder selection now happens inside the notebook using widgets, which works better in VS Code and JupyterLab.

## Project Structure

```text
transcription/
  config.py              # config.ini load/save helpers
  device.py              # CUDA / Apple Silicon / CPU detection
  exports.py             # CSV/TXT/JSON/VTT/SRT/DOCX writers
  manifest.py            # run_manifest.json helpers
  merge.py               # speaker-turn merging
  pipeline_whisperx.py   # general WhisperX batch pipeline
  pipeline_chinese.py    # Chinese ASR + translation pipeline
  pseudonyms.py          # whole-word anonymization
  setup_check.py         # environment validation
  translation.py         # Chinese -> English translation
  ui.py                  # ipywidgets control panels
```

## Credits

Built for qualitative researchers who need batch transcription, speaker attribution, and exportable research artifacts.

Derived from and inspired by:

- [WhisperX](https://github.com/m-bain/whisperX)
- [pyannote speaker diarization](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [FunASR](https://github.com/modelscope/FunASR)
- [Towards Data Science WhisperX article](https://towardsdatascience.com/unlock-the-power-of-audio-data-advanced-transcription-and-diarization-with-whisper-whisperx-and-ed9424307281)

Happy transcribing!
