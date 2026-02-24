# Musical Instrument Classifier (PyTorch)

A small PyTorch project with:
1. **Musical instrument sound classifier (CNN)** trained on audio clips converted to **mel-spectrograms**.
2. A separate **MNIST digit identifier** (feed-forward network) as a learning/demo model.

## Project structure

- `InstrumentClassifier/`
  - `TrainClassifier.py` — trains the CNN and saves `instrumentclassifier.pth`
  - `ClassifierCNN.py` — CNN architecture (`CNNNetwork`)
  - `CustomDataset.py` — `MusicalInstrumentDataset` that loads audio + labels from CSV and generates mel-spectrograms
  - `SoundInference.py` — loads `instrumentclassifier.pth` and runs a single prediction from the dataset
- `MNIST Model/`
  - `MNIST_IdentifierModel.py` — trains and saves `feedforwardnet.pth`
  - `MNIST_Inference.py` — loads `feedforwardnet.pth` and runs a single prediction
- `MLmodel.py` — an early MNIST model draft (download + model definition; not a full training script)

## Instrument classifier (audio CNN)

### Classes
`InstrumentClassifier/SoundInference.py` uses this class order:

- `sound_guitar`
- `sound_drum`
- `sound_violin`
- `sound_piano`

### Expected dataset layout

Training reads file paths + labels from CSVs and expects audio files under `data/` (relative to the repository root). Your code references:

- `data/Metadata_Train.csv`
- `data/Metadata_Test.csv`
- `data/Train_submission/Train_submission/`
- `data/Test_submission/Test_submission/`

Your CSVs should look like:

- Column 0: audio filename (or relative path within the audio directory)
- Column 1: label string (e.g. `sound_guitar`)

Example (conceptual):

```csv
file,label
clip_0001.wav,sound_guitar
clip_0002.wav,sound_piano
```

## Data processing (audio)

Audio preprocessing happens inside `InstrumentClassifier/CustomDataset.py` each time a sample is loaded.

### 1) Load waveform
- Each item loads audio with `torchaudio.load(...)` which returns:
  - `signal`: tensor shaped roughly like `(channels, samples)`
  - `sr`: the sample rate of that file

### 2) Standardize sample rate
- If the file’s sample rate is not the target rate, the dataset resamples it to:

- Target sample rate: **22050 Hz** (`SAMPLE_RATE = 22050`)

### 3) Convert to mono (mixdown)
- If an audio clip has more than one channel (stereo), it is mixed down to mono by averaging channels.
- This ensures the model always sees one-channel inputs.

### 4) Standardize clip length (fixed number of samples)
The dataset forces every clip to have exactly:

- **NUM_SAMPLES = 22050** (≈ 1 second at 22050 Hz)

To do that:
- If the clip is longer than `NUM_SAMPLES`, it is **cut** (trimmed).
- If the clip is shorter than `NUM_SAMPLES`, it is **right-padded** with zeros.

This keeps the model input size consistent.

### 5) Transform waveform → mel-spectrogram
In `TrainClassifier.py` / `SoundInference.py`, a mel-spectrogram transform is created and passed into the dataset:

- `n_fft = 1024`
- `hop_length = 512`
- `n_mels = 80`

The dataset applies this transform to the waveform, producing a mel-spectrogram tensor that acts like an “image” input to the CNN (1 channel).

### 6) Label encoding
- Labels are read from the CSV (string labels).
- The dataset builds a `label_dict` that maps each unique string label to an integer class id.
- The returned `label` is a `torch.long` tensor suitable for classification training.

## Train the instrument classifier

From the repo root:

```bash
python InstrumentClassifier/TrainClassifier.py
```

This will:
- build mel-spectrograms on the fly
- train the CNN for a fixed number of epochs
- save weights to: `instrumentclassifier.pth`

### Run instrument inference (single sample)

After training:

```bash
python InstrumentClassifier/SoundInference.py
```

This script loads `instrumentclassifier.pth`, pulls the first sample from the test dataset, and prints:

- predicted class
- expected class

## MNIST digit identifier (separate demo)

### Train MNIST model

From the repo root:

```bash
python "MNIST Model/MNIST_IdentifierModel.py"
```

This downloads MNIST (to `./data` relative to where you run the script) and trains a simple feed-forward net, saving:

- `feedforwardnet.pth`

### Run MNIST inference

```bash
python "MNIST Model/MNIST_Inference.py"
```

## Dependencies

This project uses:
- `torch`
- `torchvision` (MNIST)
- `torchaudio` (audio + mel-spectrograms)
- `pandas` (CSV annotations)
- `torchsummary` (model summary utility)

You can install the basics with:

```bash
pip install torch torchvision torchaudio pandas torchsummary
```

(Exact install commands for PyTorch can vary depending on CPU vs CUDA; follow the official PyTorch install selector if needed.)

## Notes / gotchas

- The instrument model uses `Softmax` inside the network and trains with `CrossEntropyLoss`. In PyTorch, `CrossEntropyLoss` typically expects **raw logits** (no softmax). If you see training instability, removing the final softmax from the model is a common fix.
- Paths in `TrainClassifier.py` assume you run scripts from the repo root (or at least that the relative `../data/...` paths resolve). If you run from inside `InstrumentClassifier/`, adjust accordingly.
