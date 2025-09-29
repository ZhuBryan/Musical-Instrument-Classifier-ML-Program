import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import torchaudio

class MusicalInstrumentDataset(Dataset):

    def __init__(self,
                 annotations_file,
                 audio_dir,
                 transformation,
                 target_sample_rate,
                 num_samples,
                 device): #constructor
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.device = device
        self.label_dict = {label: idx for idx, label in enumerate(self.annotations.iloc[:, 1].unique())}
        self.transformation = transformation.to(self.device)
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples

    def __len__(self): #decides how to calculate len(mid), or number of samples in the dataset
        return len(self.annotations)


    # a_list[1] is the same thing as a_list.__getitem__(1)
    #want to retrieve the waveform of the audio sample associated with the index and its label
    def __getitem__(self, index):
        audio_sample_path = self._get_audio_sample_path(index)
        label = self._get_audio_sample_label(index)
        label = torch.tensor(label, dtype=torch.long)
        signal, sr = torchaudio.load(audio_sample_path)
        signal = signal.to (self.device)
        #signal -> (num_channels, samples) -> (2, 16000) -> (1, 16000)
        signal = self._resample_if_necessary(signal, sr) #different sample rates
        signal = self._mix_down_if_necessary(signal) #could have multiple audio channels
        signal = self._cut_if_necessary(signal) #more samples than expected
        signal = self._right_pad_if_necessary(signal) #fewer samples than expected
        signal = self.transformation(signal)
        return signal, label

    def _cut_if_necessary(self, signal):
        #signal -> Tensor -> (1, num_samples) -> (1, 22050)
        if signal.shape[1] > self.num_samples:
            signal = signal[:, :self.num_samples] # :self.num_samples means leave the whole part up until self.num)samples
        return signal

    def _right_pad_if_necessary(self, signal):
        length_signal = signal.shape[1]
        if length_signal < self.num_samples:
            # [1, 1, 1] -> [1, 1, 1, 0, 0]
            padding = self.num_samples - length_signal
            last_dim_padding = (0, padding) # (1, 2) items to prepend and append
            # [1, 1, 1] -> [0, 1, 1, 1, 0, 0]
            # if padding = (1, 1, 2, 2) then [1, 1, 1] -> [2, 1, 1, 1, 2]
            signal = torch.nn.functional.pad(signal, last_dim_padding)
        return signal
    def _resample_if_necessary(self, signal, sr):
        if sr != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.target_sample_rate)
            signal = resampler(signal)
        return signal

    def _mix_down_if_necessary(self, signal):
        if signal.shape[0] > 1: # (2, 1000)
            signal = torch.mean(signal, dim=0, keepdim=True) #dim is dimension where to apply mean
        return signal

    def _get_audio_sample_path(self, index):
        return os.path.join(self.audio_dir, self.annotations.iloc[index, 0])

    def _get_audio_sample_label(self, index):
        label_str = self.annotations.iloc[index, 1]
        return self.label_dict[label_str]

if __name__ == "__main__":
    # set the target sample rate for all audio in the dataset
    SAMPLE_RATE = 22050
    NUM_SAMPLES = 22050

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print (f'Using device: {device}')

    # callable object, can pass signal in so mel_spectrogram is applied to it
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=80
    )
    # ms = mel_spectrogram(signal)

    # create training and test datasets
    def create_datasets():
        TRAIN_ANNOTATIONS = "./data/Metadata_Train.csv"
        TRAIN_AUDIO_DIR = "../data/Train_submission/Train_submission/"

        TEST_ANNOTATIONS = "./data/Metadata_Test.csv"
        TEST_AUDIO_DIR = "../data/Test_submission/Test_submission/"

        # Create datasets
        train_dataset = MusicalInstrumentDataset(TRAIN_ANNOTATIONS,
                                                 TRAIN_AUDIO_DIR,
                                                 mel_spectrogram,
                                                 SAMPLE_RATE,
                                                 NUM_SAMPLES,
                                                 device)
        test_dataset = MusicalInstrumentDataset(TEST_ANNOTATIONS,
                                                TEST_AUDIO_DIR,
                                                mel_spectrogram,
                                                SAMPLE_RATE,
                                                NUM_SAMPLES,
                                                device)

        return train_dataset, test_dataset

    train_dataset, test_dataset = create_datasets()
    print (f"There are {len(train_dataset)} training samples in the dataset and {len(test_dataset)} test samples in the dataset.")

    # retrieve first audio sample (waveform) and its label from train_dataset
    signal, label = train_dataset[0]
