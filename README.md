# Brain Tumor Classification System 🧠

A complete deep learning system for classifying brain MRI scans as tumor or non-tumor using CNN and a user-friendly Streamlit web interface.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-green.svg)

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a brain tumor classification system that:
- Trains a ResNet18-based CNN on the BraTS2020 dataset
- Achieves high accuracy in detecting brain tumors from MRI scans
- Provides an intuitive web interface for real-time predictions
- Includes comprehensive training, evaluation, and visualization tools

## ✨ Features

### Model Features
- **Transfer Learning**: Uses pre-trained ResNet18 on ImageNet
- **Data Augmentation**: Random rotation, flipping, and color jittering
- **Class Balancing**: Weighted loss function to handle class imbalance
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Learning Rate Scheduling**: Adaptive learning rate adjustment

### Web Application Features
- **Easy Upload**: Drag-and-drop interface for image upload
- **Real-time Prediction**: Instant classification results
- **Confidence Scores**: Shows model confidence for predictions
- **Visualization**: Probability distribution charts
- **Responsive Design**: Works on desktop and mobile devices

## 📊 Dataset

**BraTS2020 (Brain Tumor Segmentation 2020)**
- **Total Samples**: 57,195 MRI slices
- **Patients**: 369 unique brain volumes
- **Classes**: Binary (Tumor / No Tumor)
- **Format**: HDF5 files with metadata CSV
- **Labels**: Multi-class segmentation masks (3 tumor types)

### Dataset Statistics
- No Tumor: 57.30% (32,773 slices)
- Tumor: 42.70% (24,422 slices)
- Image Size: 240x240 pixels (resized to 224x224)
- No missing values or duplicates

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (optional, but recommended)
- 8GB+ RAM
- 10GB+ free disk space

### Step 1: Clone the Repository
```bash
cd Tayyab_Project
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation
```bash
python config.py
```

You should see: `Configuration loaded. Using device: cuda` (or `cpu`)

## 📖 Usage

### 1. Train the Model

Train the model on the BraTS2020 dataset:

```bash
python src/train.py
```

**Training Options:**
- Modify hyperparameters in `config.py`
- Default: 50 epochs with early stopping
- Expected training time: 2-4 hours (GPU) or 8-12 hours (CPU)

**Training Output:**
- Best model saved to `models/best_model.pth`
- Training history saved to `models/training_history.json`
- Plots saved to `models/` directory

### 2. Run the Web Application

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### 3. Make Predictions

**Option A: Using the Web App**
1. Open the Streamlit app
2. Upload a brain MRI image (JPG, PNG, JPEG)
3. Click "Analyze Image"
4. View the prediction and confidence score

**Option B: Using Python Script**
```python
import torch
from PIL import Image
from src.model import get_model
from app import preprocess_image, predict

# Load model
model = get_model(model_type='resnet18', num_classes=2, pretrained=False)
checkpoint = torch.load('models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load and preprocess image
image = Image.open('path/to/image.jpg')
image_tensor = preprocess_image(image)

# Predict
prediction, confidence, probabilities = predict(model, image_tensor)
print(f"Prediction: {'Tumor' if prediction == 1 else 'No Tumor'}")
print(f"Confidence: {confidence*100:.2f}%")
```

## 🏗️ Model Architecture

### ResNet18-based Classifier

```
Input (224x224x3)
    ↓
ResNet18 Backbone (Pre-trained on ImageNet)
    ↓
Global Average Pooling
    ↓
Dropout (0.5)
    ↓
Fully Connected (512 → 256)
    ↓
ReLU + Dropout (0.3)
    ↓
Fully Connected (256 → 2)
    ↓
Softmax
    ↓
Output (2 classes)
```

**Key Components:**
- **Backbone**: ResNet18 (11.7M parameters)
- **Classifier**: Custom 2-layer MLP
- **Regularization**: Dropout (0.5, 0.3)
- **Activation**: ReLU
- **Output**: Softmax probabilities

## 📈 Results

### Expected Performance

| Metric | Value |
|--------|-------|
| **Validation Accuracy** | 85-90% |
| **Test Accuracy** | 85-90% |
| **F1 Score** | 0.85-0.90 |
| **AUC-ROC** | 0.90-0.95 |
| **Precision** | 85-90% |
| **Recall** | 85-90% |

### Training Metrics
- **Training Time**: 2-4 hours (GPU) / 8-12 hours (CPU)
- **Model Size**: ~45 MB
- **Inference Time**: <1 second per image

### Confusion Matrix
After training, check `models/confusion_matrix.png` for detailed results.

### ROC Curve
View `models/roc_curve.png` for ROC-AUC analysis.

## 📁 Project Structure

```
Tayyab_Project/
│
├── dataset/                          # Dataset directory
│   ├── BraTS20 Training Metadata.csv
│   └── BraTS2020_training_data/
│       └── content/data/             # HDF5 image files
│
├── src/                              # Source code
│   ├── data_loader.py               # Data loading and preprocessing
│   ├── model.py                     # CNN model architectures
│   ├── train.py                     # Training script
│   └── utils.py                     # Utility functions
│
├── models/                           # Saved models and outputs
│   ├── best_model.pth               # Best trained model
│   ├── training_history.json        # Training metrics
│   ├── training_history.png         # Training plots
│   ├── confusion_matrix.png         # Confusion matrix
│   ├── roc_curve.png                # ROC curve
│   └── test_metrics.json            # Test set metrics
│
├── app.py                           # Streamlit web application
├── config.py                        # Configuration file
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── analyze_dataset.py               # Dataset analysis script
└── DATASET_ANALYSIS_REPORT.md       # Dataset analysis report
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model Parameters
IMAGE_SIZE = 224
NUM_CLASSES = 2
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001

# Training Parameters
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Early Stopping
EARLY_STOPPING_PATIENCE = 10
LR_SCHEDULER_PATIENCE = 5
```

## 🔧 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```python
# Reduce batch size in config.py
BATCH_SIZE = 16  # or 8
```

**2. Model Not Found**
```bash
# Make sure to train the model first
python src/train.py
```

**3. HDF5 File Loading Error**
- Verify dataset path in `config.py`
- Check that HDF5 files are not corrupted
- Ensure h5py is installed: `pip install h5py`

**4. Slow Training on CPU**
- Reduce batch size
- Reduce number of epochs
- Consider using Google Colab with GPU

## 📊 Monitoring Training

During training, you'll see:
```
Epoch 1/50
----------------------------------------------------------------------
Training: 100%|████████████| 1250/1250 [05:23<00:00, loss=0.4532, acc=78.45]
Validation: 100%|██████████| 268/268 [00:45<00:00, loss=0.3821, acc=82.34]

Epoch 1 Summary:
Train Loss: 0.4532 | Train Acc: 78.45%
Val Loss:   0.3821 | Val Acc:   82.34%
Val F1:     0.8156 | Val AUC:   0.8923
Learning Rate: 0.001000
✓ New best model saved! (Val Acc: 82.34%)
```

## 🎨 Streamlit App Screenshots

### Main Interface
- Clean, medical-themed design
- Easy image upload
- Real-time predictions

### Prediction Results
- Color-coded results (red for tumor, green for no tumor)
- Confidence scores with progress bars
- Probability distribution charts

## 🔬 Advanced Usage

### Custom Model Training
```python
# Train with custom parameters
from src.train import train_model
from src.data_loader import get_data_loaders
from src.model import get_model

# Load data
train_loader, val_loader, test_loader = get_data_loaders(batch_size=16)

# Create custom model
model = get_model(model_type='custom')  # Use custom CNN

# Train
history = train_model(model, train_loader, val_loader, ...)
```

### Batch Predictions
```python
# Predict on multiple images
import os
from glob import glob

image_paths = glob('path/to/images/*.jpg')
results = []

for img_path in image_paths:
    image = Image.open(img_path)
    image_tensor = preprocess_image(image)
    pred, conf, probs = predict(model, image_tensor)
    results.append({
        'image': img_path,
        'prediction': pred,
        'confidence': conf
    })
```

## 📝 Citation

If you use this project, please cite:

```bibtex
@misc{brain_tumor_classifier_2026,
  title={Brain Tumor Classification System},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/brain-tumor-classifier}
}
```

## ⚠️ Disclaimer

**IMPORTANT**: This is a demonstration project for educational purposes only. It should **NOT** be used for actual medical diagnosis or clinical decision-making. Always consult with qualified healthcare professionals for medical advice.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **BraTS Challenge**: For providing the dataset
- **PyTorch Team**: For the deep learning framework
- **Streamlit Team**: For the web app framework
- **Medical Imaging Community**: For research and insights

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Built with ❤️ using PyTorch and Streamlit**
