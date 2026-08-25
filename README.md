# Convolutional-Neural-Networks-on-MNIST-
MNIST Image Classification Comparison
This project explores and compares three different approaches to classifying the MNIST handwritten digit dataset. The script reads the raw IDX data files, trains three distinct models (a statistical template matcher, a 1D CNN, and a 2D CNN) using PyTorch, and evaluates their performance using scikit-learn metrics and visual confusion matrices.

Features
Parses raw MNIST IDX file formats directly into a custom PyTorch Dataset.

Implements a baseline manual template-matching algorithm using Euclidean distance.

Implements and trains a 1-Dimensional Convolutional Neural Network (CNN).

Implements and trains a 2-Dimensional Convolutional Neural Network (CNN).

Generates validation accuracies, detailed classification reports, and visual confusion matrices for all three methods.

Prerequisites
Ensure you have Python installed along with the following required libraries:

torch

torchvision

numpy

scikit-learn

matplotlib

tqdm

You can install the necessary dependencies using pip:
pip install torch torchvision numpy scikit-learn matplotlib tqdm

Dataset Setup
This script requires the original MNIST dataset in its raw IDX format. You will need the following four files:

train-images.idx3-ubyte

train-labels.idx1-ubyte

t10k-images.idx3-ubyte

t10k-labels.idx1-ubyte

Important: Before running the script, update the data_dir variable in the code to point to the directory where your MNIST files are stored. The default path is currently set to:
data_dir = '/home/lar/hadam/lar/CNN/data'

Models Implemented
1. Manual Template Matching
This statistical baseline calculates the average pixel values for each digit (0-9) across the entire training set to create a "template" for each class. During testing, it compares the test images to these templates and classifies them based on the minimum Euclidean distance.

2. 1D Convolutional Neural Network
This PyTorch model flattens the 28x28 images into a 1-dimensional array of 784 pixels. It then applies 1D convolutions (nn.Conv1d) and max pooling to extract sequential features before passing the data through fully connected linear layers.

3. 2D Convolutional Neural Network
This is a standard spatial PyTorch model for image processing. It maintains the 28x28 structure of the images and applies 2D convolutions (nn.Conv2d) and spatial max pooling to extract structural features, followed by fully connected linear layers.

Outputs
When the script completes its training and evaluation loops, it will generate the following outputs:

Terminal Output: The script prints the overall validation accuracy and a comprehensive scikit-learn classification report (precision, recall, f1-score) for each of the three models.

Saved Visualizations: The script saves three confusion matrix images in the working directory to help visualize the classification performance and common misclassifications:

manual_confusion_matrix.png

1D_cnn_confusion_matrix.png

2D_cnn_confusion_matrix.png

Hyperparameters
You can modify the network's learning behavior by adjusting the hyperparameters at the top of the script:

batch_size: 64

learning_rate: 0.001

num_epochs: 10

device: CPU (can be updated to 'cuda' or 'mps' for hardware acceleration)
