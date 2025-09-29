import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

#day 1: learned how to create API token from kaggle, downloaded and extracted the audio dataset
#also finished MNIST Identifier Model and Inference
Batch_size = 128
EPOCHS = 100
LEARNING_RATE = 0.001
class FeedForwardNet(nn.Module):
    def __init__(self): #defines layers
        super(FeedForwardNet, self).__init__()
        self.flatten = nn.Flatten()
        self.dense_layers = nn.Sequential(
            nn.Linear(28*28, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )
        self.softmax = nn.Softmax(dim=1)
    def forward(self, input_data): #specifies the data flow/forward pass
        flattened_data = self.flatten(input_data)
        logits = self.dense_layers(flattened_data)
        predictions = self.softmax(logits)
        return predictions

def download_mnist_datasets():
    train_data = datasets.MNIST(
        root='./data', #dataset stored under new folder called data
        download=True,
        train = True,
        transform=ToTensor()
    )
    test_data = datasets.MNIST(
        root='./data',
        download=True,
        train=False,
        transform=ToTensor()
    )
    return train_data, test_data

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
    #download MNIST dataset
    train_data, test_data = download_mnist_datasets()
    print ("MNIST dataset downloaded")

    #create a data loader for the train set
    train_data_loader = DataLoader(train_data, batch_size=Batch_size, shuffle=True)

    #building the model
    if torch.cuda.is_available():#to check what device to use, find if cuda or gpa acceleration is available
        device = "cuda"
    else:
        device = "cpu"
    print (f"Using {device} device")
    feed_forward_net = FeedForwardNet().to(device)

    #instantiate loss function + optimiser
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(feed_forward_net.parameters(), lr=LEARNING_RATE)
    #train model
    train(feed_forward_net, train_data_loader, loss_fn, optimizer, device, EPOCHS)

    torch.save(feed_forward_net.state_dict(), "feedforwardnet.pth")
    print("Model trained and stored at feedforwardnet.pth")