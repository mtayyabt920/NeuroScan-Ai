# Quick Start Guide - Brain Tumor Classification System

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies (2 minutes)

Open your terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

**What this does:**
- Installs PyTorch for deep learning
- Installs Streamlit for the web interface
- Installs all required libraries (h5py, numpy, pandas, etc.)

**Troubleshooting:**
- If you get errors, try: `pip install --upgrade pip` first
- For GPU support, install PyTorch with CUDA from pytorch.org

---

### Step 2: Train the Model (2-4 hours on GPU, 8-12 hours on CPU)

Run the training script:

```bash
python src/train.py
```

**What happens during training:**
1. Loads 57,195 brain MRI images from the dataset
2. Splits data into train/validation/test sets (70/15/15)
3. Trains ResNet18 model for up to 50 epochs
4. Saves best model to `models/best_model.pth`
5. Generates training plots and metrics

**You'll see output like this:**
```
Loading data...
Total samples: 57,195
Train samples: 40,036 (Tumor: 17,095, No Tumor: 22,941)
Val samples: 8,579 (Tumor: 3,663, No Tumor: 4,916)
Test samples: 8,580 (Tumor: 3,664, No Tumor: 4,916)

Creating model...
Model created with 11,689,538 parameters

Starting training on cuda...
Epoch 1/50
----------------------------------------------------------------------
Training: 100%|████████| 1250/1250 [05:23<00:00]
Validation: 100%|████████| 268/268 [00:45<00:00]

Epoch 1 Summary:
Train Loss: 0.4532 | Train Acc: 78.45%
Val Loss:   0.3821 | Val Acc:   82.34%
✓ New best model saved! (Val Acc: 82.34%)
```

**Expected Results:**
- Validation Accuracy: 85-90%
- Test Accuracy: 85-90%
- F1 Score: 0.85-0.90

**Tips:**
- Training will take 2-4 hours on GPU, 8-12 hours on CPU
- You can stop training early with Ctrl+C (best model is already saved)
- Reduce `BATCH_SIZE` in `config.py` if you run out of memory

---

### Step 3: Run the Web App (30 seconds)

Launch the Streamlit interface:

```bash
streamlit run app.py
```

**What happens:**
1. Streamlit opens in your browser at `http://localhost:8501`
2. You'll see a professional web interface
3. Upload a brain MRI image
4. Get instant predictions!

**Using the App:**
1. Click "Browse files" to upload an image
2. Select a brain MRI scan (JPG, PNG, or JPEG)
3. Click "🔬 Analyze Image"
4. View the prediction and confidence score

**Example Output:**
```
✅ No Tumor
95.3% Confidence

Prediction Probabilities:
No Tumor: 95.32%
Tumor: 4.68%
```

---

## 📊 What You Get

After completing all steps, you'll have:

### 1. Trained Model
- **Location**: `models/best_model.pth`
- **Size**: ~45 MB
- **Accuracy**: 85-90%

### 2. Training Visualizations
- `models/training_history.png` - Loss and accuracy curves
- `models/confusion_matrix.png` - Classification matrix
- `models/roc_curve.png` - ROC-AUC curve

### 3. Web Application
- Professional UI for predictions
- Real-time image analysis
- Confidence scores and visualizations

### 4. Metrics
- `models/test_metrics.json` - Detailed performance metrics
- `models/training_history.json` - Training progress

---

## 🎯 Testing the System

### Option 1: Use Dataset Images

Navigate to your dataset folder and select any image:
```
dataset/BraTS2020_training_data/content/data/volume_41_slice_50.h5
```

Note: The app accepts JPG/PNG, so you might need to convert HDF5 files first.

### Option 2: Use Your Own Images

Upload any brain MRI scan in JPG, PNG, or JPEG format.

---

## ⚙️ Configuration (Optional)

Edit `config.py` to customize:

```python
# Reduce batch size if running out of memory
BATCH_SIZE = 16  # Default: 32

# Reduce epochs for faster training
NUM_EPOCHS = 20  # Default: 50

# Change image size
IMAGE_SIZE = 128  # Default: 224 (faster but less accurate)
```

---

## 🐛 Common Issues & Solutions

### Issue 1: "CUDA out of memory"
**Solution:**
```python
# In config.py, reduce batch size:
BATCH_SIZE = 16  # or even 8
```

### Issue 2: "Model checkpoint not found"
**Solution:**
```bash
# Make sure you trained the model first:
python src/train.py
```

### Issue 3: "Module not found"
**Solution:**
```bash
# Reinstall dependencies:
pip install -r requirements.txt
```

### Issue 4: Training is too slow
**Solutions:**
- Use a GPU (CUDA)
- Reduce `NUM_EPOCHS` in `config.py`
- Reduce `BATCH_SIZE` in `config.py`
- Use Google Colab with free GPU

---

## 📈 Monitoring Training Progress

While training, you can:

1. **Watch the console output** - Shows loss and accuracy in real-time
2. **Check saved plots** - Training history is saved after each epoch
3. **Monitor GPU usage** - Use `nvidia-smi` (if using GPU)

---

## 🎨 Streamlit App Features

### Main Features:
- ✅ Drag-and-drop image upload
- ✅ Real-time prediction
- ✅ Confidence scores
- ✅ Probability distribution charts
- ✅ Model performance metrics
- ✅ Responsive design

### Sidebar Information:
- Model accuracy and metrics
- Usage instructions
- Important disclaimers

---

## 🔄 Retraining the Model

To retrain with different settings:

1. Edit `config.py` with new parameters
2. Delete old model: `rm models/best_model.pth`
3. Run training again: `python src/train.py`

---

## 📊 Expected Timeline

| Task | Time |
|------|------|
| Install dependencies | 2-5 minutes |
| Train model (GPU) | 2-4 hours |
| Train model (CPU) | 8-12 hours |
| Launch web app | 30 seconds |
| Make predictions | <1 second each |

---

## ✅ Success Checklist

- [ ] Dependencies installed successfully
- [ ] Training completed without errors
- [ ] Model saved to `models/best_model.pth`
- [ ] Validation accuracy > 80%
- [ ] Streamlit app launches successfully
- [ ] Can upload and classify images
- [ ] Predictions make sense

---

## 🎓 Next Steps

After getting everything working:

1. **Experiment with hyperparameters** in `config.py`
2. **Try different model architectures** in `src/model.py`
3. **Add more data augmentation** in `src/data_loader.py`
4. **Customize the UI** in `app.py`
5. **Deploy to cloud** (Streamlit Cloud, Heroku, etc.)

---

## 📞 Need Help?

If you encounter issues:

1. Check the main `README.md` for detailed documentation
2. Review error messages carefully
3. Check `config.py` settings
4. Verify dataset path is correct
5. Ensure all dependencies are installed

---

## 🎉 Congratulations!

You now have a fully functional brain tumor classification system with:
- ✅ Deep learning model (ResNet18)
- ✅ 85-90% accuracy
- ✅ Professional web interface
- ✅ Real-time predictions

**Ready to classify brain tumors with AI!** 🧠🤖
