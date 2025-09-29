import torch
import torchaudio
from ClassifierCNN import CNNNetwork
from CustomDataset import MusicalInstrumentDataset
from TrainClassifier import TRAIN_AUDIO_DIR, TEST_AUDIO_DIR, TRAIN_ANNOTATIONS, TEST_ANNOTATIONS, SAMPLE_RATE, NUM_SAMPLES


class_mapping = [
    "sound_guitar",
    "sound_drum",
    "sound_violin",
    "sound_piano",
]


def predict(model, input, target, class_mapping):
    model.eval()
    with torch.no_grad():
        predictions = model(input)

        #Tensor (1, 10) -> [[0.01, 0.1, 0.3, ...., 0.6]] , one input, ten classes
        # adds up to 1 because using softmax. find index with highest value

        predicted_index = predictions[0].argmax(0)
        predicted = class_mapping[predicted_index]
        expected = class_mapping[target]
    return predicted, expected

if __name__ == "__main__":
    #load back the model
    cnn = CNNNetwork()
    state_dict = torch.load("instrumentclassifier.pth")
    cnn.load_state_dict(state_dict)

    #load musical instrument dataset
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=80
    )

    train_dataset = MusicalInstrumentDataset(TRAIN_ANNOTATIONS,
                                             TRAIN_AUDIO_DIR,
                                             mel_spectrogram,
                                             SAMPLE_RATE,
                                             NUM_SAMPLES,
                                             "cpu")
    test_dataset = MusicalInstrumentDataset(TEST_ANNOTATIONS,
                                            TEST_AUDIO_DIR,
                                            mel_spectrogram,
                                            SAMPLE_RATE,
                                            NUM_SAMPLES,
                                            "cpu")

    #get a sample from the test dataset for inference
    input, target = test_dataset[0][0], test_dataset[0][1]
    input = input.unsqueeze(0)
    print(input.shape)
    #make an inference
    predicted, expected = predict(cnn, input, target, class_mapping)

    print (f"Predicted: {predicted}, Expected: {expected}")