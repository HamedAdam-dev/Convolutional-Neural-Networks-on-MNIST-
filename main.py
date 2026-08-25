import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
import struct,os
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision import transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, accuracy_score

# hyperparameters
batch_size = 64
learning_rate = 0.001
num_epochs = 10
device = torch.device('cpu' )

####################################################### LOAD-DATA #######################################################################
def read_idx(data_dir):
    """Read IDX file format"""
    with open(data_dir, 'rb') as f:
        zero, data_type, dims = struct.unpack('>HBB', f.read(4))
        shape = tuple(struct.unpack('>I', f.read(4))[0] for d in range(dims))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)
class CustomMNISTDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        image = torch.tensor(image, dtype=torch.float32)
        image = image / 255.0
        image = image.unsqueeze(0)  # (1, 28, 28)

        if self.transform:
            image = self.transform(image)

        return image, label
data_dir = '/home/lar/hadam/lar/CNN/data'

train_images = read_idx(os.path.join(data_dir, 'train-images.idx3-ubyte'))
train_labels = read_idx(os.path.join(data_dir, 'train-labels.idx1-ubyte'))

test_images = read_idx(os.path.join(data_dir, 't10k-images.idx3-ubyte'))
test_labels = read_idx(os.path.join(data_dir, 't10k-labels.idx1-ubyte'))

train_dataset = CustomMNISTDataset(train_images, train_labels)
test_dataset = CustomMNISTDataset(test_images, test_labels)

train_loader = torch.utils.data.DataLoader(train_dataset , batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

####################################################### TRAIN #######################################################################

sums= np.zeros((10,28,28), dtype=np.float64)
counter= np.zeros(10,dtype=np.int64)
for images,labels in train_dataset:
    img= images.squeeze(0).numpy()
    sums[labels]+=img
    counter[labels]+=1
templates = sums/counter[:,None,None]

manual_y_true, manual_y_pred=[],[]
for images,labels in test_dataset:
    img=images.squeeze(0).numpy() 
    dists=np.sqrt(((templates-img)**2).sum(axis=(1, 2)))
    manual_y_pred.append(int(np.argmin(dists)))
    manual_y_true.append(int(labels))

class one_D_ModelCNN(nn.Module):
    def __init__(self):
        super(one_D_ModelCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=6, kernel_size=5)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(in_channels=6, out_channels=16, kernel_size=5)

        self.fc1 = nn.Linear(16 * 193, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = x.view(x.size(0), 1, -1)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

one_D_model = one_D_ModelCNN().to(device)
one_D_model_criterion = nn.CrossEntropyLoss()
one_D_model_optimizer = optim.Adam(one_D_model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    one_D_model.train()
    for images, labels in tqdm(train_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = one_D_model(images)
        loss = one_D_model_criterion(outputs, labels)
        one_D_model_optimizer.zero_grad()
        loss.backward()
        one_D_model_optimizer.step()

class two_D_ModelCNN(nn.Module):
    def __init__(self):
        super(two_D_ModelCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

two_D_model = two_D_ModelCNN().to(device)
two_D_model_criterion = nn.CrossEntropyLoss()
two_D_model_optimizer = optim.Adam(two_D_model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    two_D_model.train()
    for images, labels in tqdm(train_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = two_D_model(images)
        loss = two_D_model_criterion(outputs, labels)
        two_D_model_optimizer.zero_grad()
        loss.backward()
        two_D_model_optimizer.step()
        
        
        
        

####################################################### EVALUATE-MODEL #######################################################################

two_D_model.eval()
one_D_model.eval()

one_D_model_y_true = []
one_D_model_y_pred = []

two_D_model_y_true = []
two_D_model_y_pred = []

val_accuracy = accuracy_score(manual_y_true, manual_y_pred) 
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Classification Report:\n{classification_report(manual_y_true, manual_y_pred)}")
cm = confusion_matrix(manual_y_true, manual_y_pred)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
display.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.savefig('manual_confusion_matrix')

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = one_D_model(images)
        _, predicted = torch.max(outputs.data, 1)

        one_D_model_y_true.extend(labels.cpu().numpy())
        one_D_model_y_pred.extend(predicted.cpu().numpy())

val_accuracy = accuracy_score(one_D_model_y_true, one_D_model_y_pred) 
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Classification Report:\n{classification_report(one_D_model_y_true, one_D_model_y_pred)}")
cm = confusion_matrix(one_D_model_y_true, one_D_model_y_pred)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
display.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.savefig('1D_cnn_confusion_matrix')

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = two_D_model(images)
        _, predicted = torch.max(outputs.data, 1)

        two_D_model_y_true.extend(labels.cpu().numpy())
        two_D_model_y_pred.extend(predicted.cpu().numpy())
        
val_accuracy = accuracy_score(two_D_model_y_true, two_D_model_y_pred) 
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Classification Report:\n{classification_report(two_D_model_y_true, two_D_model_y_pred)}")
cm = confusion_matrix(two_D_model_y_true, two_D_model_y_pred)
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
display.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.savefig('2D_cnn_confusion_matrix')

