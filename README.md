# Convolutional Neural Networks on MNIST

A compact project that compares three approaches for classifying the MNIST handwritten digits dataset. The code reads the raw IDX MNIST files, trains three models, and reports/visualizes their validation performance.

## Features

- Parses raw MNIST IDX files into a custom PyTorch Dataset.
- Implements a statistical baseline using manual template matching (Euclidean distance).
- Implements and trains a 1D Convolutional Neural Network (Conv1D) on flattened images.
- Implements and trains a 2D Convolutional Neural Network (Conv2D) on 28×28 images.
- Produces validation accuracies, classification reports, and confusion matrix visualizations for each method.

## Requirements

- Python 3.8+
- torch
- torchvision
- numpy
- scikit-learn
- matplotlib
- tqdm

Install dependencies with pip:

pip install torch torchvision numpy scikit-learn matplotlib tqdm

## Dataset setup

This project expects the original MNIST dataset in raw IDX format. Place the following files in a directory and update the `data_dir` variable in the script to point to that directory:

- train-images.idx3-ubyte
- train-labels.idx1-ubyte
- t10k-images.idx3-ubyte
- t10k-labels.idx1-ubyte

The script currently uses the default path:

```python
data_dir = '/home/lar/hadam/lar/CNN/data'
```

Change this to your local path before running.

## Models implemented

1. Manual Template Matching
   - Creates an average template image for each digit (0–9) from the training set.
   - Classifies test images by finding the template with smallest Euclidean distance.

2. 1D Convolutional Neural Network (Conv1D)
   - Flattens 28×28 images to length-784 and treats them as a sequence for Conv1D layers.
   - Uses Conv1d + pooling + fully connected layers.

3. 2D Convolutional Neural Network (Conv2D)
   - Keeps spatial 28×28 structure and applies Conv2d + pooling layers.
   - Typical image classification architecture for small images.

## Running the code

1. Update `data_dir` to your MNIST folder.
2. Verify required packages are installed.
3. Run the main script (for example):

python main.py

The script will train/evaluate each model and print validation accuracy and a scikit-learn classification report.

## Outputs

The script saves the following confusion matrix images to the working directory:

- manual_confusion_matrix.png
- 1D_cnn_confusion_matrix.png
- 2D_cnn_confusion_matrix.png

It also prints overall validation accuracy and a detailed classification report (precision, recall, f1-score) for each model.

## Hyperparameters

Adjust these variables at the top of the script as needed:

- batch_size (default: 64)
- learning_rate (default: 0.001)
- num_epochs (default: 10)
- device (default: 'cpu', change to 'cuda' or 'mps' if available)

## Notes & Suggestions

- Using `cuda` when available will significantly speed up the CNN training.
- The manual template matcher is a simple baseline — expect CNNs to outperform it.
- Consider adding a requirements.txt or environment.yml for reproducible environments.

## License

This repository is provided as-is. Add a LICENSE file if you wish to specify reuse terms.

## Contact

Questions or suggestions? Open an issue or contact the repository owner.
