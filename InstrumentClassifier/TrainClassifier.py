import torch
import torchaudio
import os
from torch import nn
from torch.utils.data import DataLoader

from CustomDataset import MusicalInstrumentDataset
from ClassifierCNN import CNNNetwork
Batch_size = 128
EPOCHS = 10
LEARNING_RATE = 0.001

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_ANNOTATIONS = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'Metadata_Train.csv')
TRAIN_AUDIO_DIR = "../data/Train_submission/Train_submission/"

TEST_ANNOTATIONS = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'Metadata_Test.csv')
TEST_AUDIO_DIR = "../data/Test_submission/Test_submission/"

SAMPLE_RATE = 22050
NUM_SAMPLES = 22050
def create_data_loader(train_data, batch_size):
    train_dataloader = DataLoader(train_data, batch_size=batch_size)
    return train_dataloader

def train_one_epoch(model, data_loader, loss_fn, optimizer, device):
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        #calculate loss
        predictions = model(inputs)
        loss = loss_fn(predictions, targets)

        #backpropogate loss and update weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print (f"Loss: {loss.item()}")


def train(model, data_loader, loss_fn, optimizer, device, epochs):
    for i in range (epochs):
        print (f"Epoch {i+1}")
        train_one_epoch(model, data_loader, loss_fn, optimizer, device)
        print("-----------")
    print("Training complete")
if __name__ == '__main__':
    if torch.cuda.is_available():#to check what device to use, find if cuda or gpa acceleration is available
        device = "cuda"
    else:
        device = "cpu"
    print (f"Using {device} device")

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
                                                 device)
    test_dataset = MusicalInstrumentDataset(TEST_ANNOTATIONS,
                                                TEST_AUDIO_DIR,
                                                mel_spectrogram,
                                                SAMPLE_RATE,
                                                NUM_SAMPLES,
                                                device)

    #create a data loader for the train set
    train_data_loader = create_data_loader(train_dataset, batch_size=Batch_size)

    #building the model

    feed_forward_net = CNNNetwork().to(device)

    #instantiate loss function + optimiser
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(feed_forward_net.parameters(), lr=LEARNING_RATE)
    #train model
    train(feed_forward_net, train_data_loader, loss_fn, optimizer, device, EPOCHS)

    torch.save(feed_forward_net.state_dict(), "instrumentclassifier.pth")
    print("Model trained and stored at instrumentclassifier.pth")