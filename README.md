# Cat vs Dog Classifier

A deep learning image classification project that uses a **Convolutional Neural Network (CNN)** built with TensorFlow and Keras to distinguish between images of cats and dogs.

The project includes a complete model training pipeline in Google Colab and an interactive Streamlit application that allows users to upload images and receive predictions.

## Project Overview

The objective of this project is to develop an image classification model capable of identifying whether an uploaded image contains a cat or a dog.

The model is trained using a labeled dataset of cat and dog images. Images are resized, normalized, and augmented before being passed through a custom CNN architecture.

The trained model is integrated into a Streamlit application for real-time image classification.

## Features

- Binary image classification: Cat or Dog.
- Custom CNN architecture built using TensorFlow/Keras.
- Image preprocessing and normalization.
- Data augmentation to improve generalization.
- Batch Normalization and L2 regularization.
- Dropout layers to reduce overfitting.
- Interactive Streamlit interface.
- Prediction confidence displayed with the predicted class.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN model development |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Pillow (PIL) | Image processing |
| Streamlit | Web application |
| Google Colab | Model training with GPU support |

## Model Architecture

The project implements a custom Convolutional Neural Network.

The architecture consists of:

1. Data Augmentation
2. Convolutional Layer (32 filters) + MaxPooling + Batch Normalization
3. Convolutional Layer (64 filters) + MaxPooling + Batch Normalization
4. Convolutional Layer (128 filters) + MaxPooling + Batch Normalization
5. Global Average Pooling
6. Dense Layer (128 neurons) + Dropout
7. Dense Layer (64 neurons) + Dropout
8. Output Layer (1 neuron with Sigmoid activation)

**Regularization techniques:**
- L2 Kernel Regularization
- Dropout
- Batch Normalization
- Random image augmentation

## Dataset

The project uses the Dogs vs Cats image dataset.

| Dataset | Number of Images |
|---|---:|
| Training | 20,000 |
| Validation | 5,000 |
| Total | 25,000 |

**Image preprocessing:**
- Images resized to 256 × 256 pixels.
- Pixel values normalized to the range [0, 1].
- Batch size of 32.
- TensorFlow dataset prefetching for improved input pipeline performance.

**Data augmentation:**
- Random horizontal flipping.
- Random rotation.
- Random zoom.
- Random contrast adjustment.

## Project Structure

```text
Cat-vs-Dog-Classifier/
│
├── Cat_vs_Dog.ipynb          # CNN training notebook
├── app.py                    # Streamlit prediction application
├── dogs_vs_cats_model.keras  # Trained model (generated after training)
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/sahilc497/Cat-vs-Dog-Classifier.git
cd Cat-vs-Dog-Classifier
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install tensorflow numpy pandas matplotlib pillow streamlit
```

### 4. Train the Model

Open `Cat_vs_Dog.ipynb` in Google Colab or Jupyter Notebook.

Run the notebook cells to:
- Load the dataset.
- Preprocess and augment images.
- Build the CNN architecture.
- Train the model.
- Save the trained model.

The notebook saves the model as:

```text
dogs_vs_cats_model.keras
```

Place this file in the project root directory alongside `app.py`.

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Upload a JPG, JPEG, or PNG image to get a prediction.

## Prediction Workflow

1. Upload an image through the Streamlit interface.
2. The image is displayed in the application.
3. The image is resized to 256 × 256 pixels.
4. Pixel values are normalized.
5. The trained CNN generates a prediction.
6. The application displays either Cat or Dog with its prediction confidence.

## Future Improvements

- Add model evaluation metrics and a confusion matrix.
- Improve classification accuracy through hyperparameter tuning.
- Experiment with transfer learning architectures such as MobileNetV2.
- Add prediction history and image download functionality.
- Deploy the application to Streamlit Community Cloud.

## Author

**Sahil Chavan**

GitHub: https://github.com/sahilc497

---

*This project demonstrates the application of convolutional neural networks, image preprocessing, data augmentation, and deep learning-based image classification.*
