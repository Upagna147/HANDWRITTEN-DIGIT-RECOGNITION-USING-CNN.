# HANDWRITTEN-DIGIT-RECOGNITION-USING-CNN.
🖼️ MNIST Digit Classification with CNN and Optional K-Means Noise Removal
This project demonstrates the classification of handwritten digits from the MNIST dataset using a Convolutional Neural Network (CNN) implemented in TensorFlow/Keras.
An optional K-Means based noise removal (KMNR) step is included to enhance image clarity before training.

📌 Project Features
Dataset: MNIST (60,000 training + 10,000 test images of digits 0–9)

Model: CNN with two convolutional + pooling layers, dropout regularization, and dense layers.

Preprocessing:

Pixel value normalization

Reshaping for channel compatibility

One-hot encoding of labels

Optional: K-Means clustering to reduce noise in the images

Training: 5 epochs with Adam optimizer and categorical cross-entropy loss

Evaluation: Test set accuracy and sample predictions visualization

🛠️ Steps in the Code
Load and preprocess MNIST dataset

Normalize pixel values to [0,1]

Reshape to (28, 28, 1)

One-hot encode labels

Optional Noise Removal with K-Means

Each pixel intensity clustered into n_clusters groups

Pixel values replaced with corresponding cluster center

CNN Architecture

Conv2D(32, kernel_size=3, activation='relu')

MaxPooling2D(pool_size=2)

Conv2D(64, kernel_size=3, activation='relu')

MaxPooling2D(pool_size=2)

Flatten()

Dropout(0.5)

Dense(128, activation='relu')

Dense(10, activation='softmax')

Model Compilation

Optimizer: Adam

Loss: Categorical Crossentropy

Metrics: Accuracy

Model Training

Epochs: 5

Batch Size: 128

Validation Split: 10%

Evaluation & Prediction

Displays test accuracy

Shows first 5 test images with predicted labels

📊 Example Output
Test Accuracy: ~99% (without KMNR, may vary)

Sample Predictions: Displays images with predicted digit labels

🚀 How to Run
bash
Copy
Edit
pip install numpy pandas matplotlib scikit-learn tensorflow
python mnist_cnn.py
