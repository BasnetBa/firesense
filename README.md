# 🔥 FIRESENSE — Fire & Smoke Detection
**CMS22202 Computer Vision and AI | Ravensbourne University London**

## Project Overview
A deep learning system that classifies surveillance camera images into three categories:
- 🔥 **Fire**
- 💨 **Smoke**
- ✅ **Normal**

**Model:** MobileNetV2 (Transfer Learning) + custom classification head  
**Dataset:** FIRESENSE — 300 images, 3 classes (101 each)  
**Framework:** TensorFlow / Keras  

---

## 📁 Project Structure
```
firesense_project/
│
├── train.py              # Main training script
├── predict.py            # Inference / demo script
├── explore_dataset.py    # Dataset visualisation
├── requirements.txt      # Python dependencies
├── README.md             # This file
│
└── firesense_dataset/    # ← Place dataset here
    ├── fire/
    ├── smoke/
    └── normal/
```

---

## ⚙️ Setup in VS Code

### 1. Open Terminal in VS Code
`Ctrl + `` ` `` ` (backtick) or  **Terminal → New Terminal**

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate it
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Place the dataset
Unzip `firesense_dataset.zip` so the folder structure is:
```
firesense_project/
└── firesense_dataset/
    ├── fire/      (fire_0000.jpg … fire_0100.jpg)
    ├── smoke/     (smoke_0000.jpg … smoke_0100.jpg)
    └── normal/    (normal_0000.jpg … normal_0100.jpg)
```

---

## 🚀 Running the Project

### Step 1 — Explore the dataset
```bash
python explore_dataset.py
```
Generates: `dataset_samples.png`, `class_distribution.png`, `pixel_intensity.png`

### Step 2 — Train the model
```bash
python train.py
```
Generates: `firesense_model.h5`, `training_curves.png`, `confusion_matrix.png`, `metrics.json`

### Step 3 — Run predictions
```bash
# Single image
python predict.py --image firesense_dataset/fire/fire_0001.jpg

# Batch demo (9 random samples from dataset)
python predict.py --batch
```

---

## 🧠 Model Architecture
```
Input (224×224×3)
    ↓
MobileNetV2 backbone (ImageNet pretrained, frozen initially)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(256, ReLU) → Dropout(0.4)
    ↓
Dense(128, ReLU) → Dropout(0.3)
    ↓
Dense(3, Softmax)  ← fire / normal / smoke
```

**Training strategy:**
1. Phase 1 — Freeze backbone, train head only (30 epochs)
2. Phase 2 — Unfreeze top 30 layers, fine-tune at low LR (15 epochs)

---

## 📊 Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Training/Validation curves

---

## 📚 References
- Géron, A. (2019) *Hands-on Machine Learning with Scikit-Learn, Keras, and TensorFlow*. 2nd ed. O'Reilly Media.
- Howard, A.G. et al. (2017) 'MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications'. arXiv:1704.04861.
- TensorFlow (2024) *Keras documentation*. Available at: https://keras.io
