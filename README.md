# 🎯 Terrain Adaptive Camouflage Pattern Generation using GAN

An AI-driven system that analyzes terrain satellite imagery and automatically generates adaptive camouflage patterns using a Deep Convolutional GAN (DCGAN) trained on the EuroSAT dataset. Deployed as an interactive web application on Streamlit.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [System Architecture](#system-architecture)
- [Working Methodology](#working-methodology)
- [Training Details](#training-details)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Team](#team)

---

## 🧠 Overview

Traditional camouflage patterns are hand-crafted for fixed terrains (forests, deserts, urban zones) and become ineffective when environments shift. This project solves that by building a GAN-based intelligent system that:

1. Learns terrain-specific colors, textures, and environmental patterns from satellite imagery.
2. Accepts a real terrain image as input.
3. Automatically generates a visually suitable, adaptive camouflage pattern as output.

---

## ❗ Problem Statement

Traditional camouflage systems are manually designed for specific terrains and cannot automatically adapt to changing environments. This reduces their effectiveness in dynamic surroundings. An AI-based system is required that can analyze terrain images and generate camouflage patterns suited to the environment.

---

## 🎯 Objectives

- Develop a GAN-based system for automatic camouflage pattern generation.
- Train the model using EuroSAT satellite images of different terrain classes.
- Learn terrain-specific colors, textures, and environmental patterns.
- Generate adaptive camouflage patterns based on input terrain images.
- Improve output quality using image processing and post-processing techniques.
- Deploy the system through Streamlit for real-time camouflage generation.

---

## 📦 Dataset

**EuroSAT Dataset** — Satellite images of land-use classes captured from Sentinel-2 satellite data.

| Class | Images |
|---|---|
| Forest | 3000 |
| River | 3000 |
| Residential | 3000 |
| Pasture | 3000 |
| Herbaceous Vegetation | 3000 |

**Total: 15,000 images across 5 terrain classes**

Each image is a 64×64 RGB satellite patch representing a distinct terrain type.

---

## 🏗️ Model Architecture

### Generator (G)

| Layer | Details | Output Shape |
|---|---|---|
| Fully Connected | Maps latent vector (256) to feature map | 1 × 16384 |
| Reshape | Reshape to 256 × 8 × 8 | 256 × 8 × 8 |
| ConvTranspose2D | 256 → 128 channels, 4×4 kernel, stride 2, padding 1 | 128 × 16 × 16 |
| BatchNorm + ReLU | — | 128 × 16 × 16 |
| ConvTranspose2D | 128 → 64 channels, 4×4 kernel, stride 2, padding 1 | 64 × 32 × 32 |
| BatchNorm + ReLU | — | 64 × 32 × 32 |
| ConvTranspose2D | 64 → 32 channels, 4×4 kernel, stride 2, padding 1 | 32 × 64 × 64 |
| BatchNorm + ReLU | — | 32 × 64 × 64 |
| Conv2D Output | 32 → 3 channels (RGB), 3×3 kernel, stride 1, padding 1 | 3 × 64 × 64 |
| Tanh Activation | — | 3 × 64 × 64 |

**Output:** Generated terrain image (64 × 64 × 3)

### Discriminator (D)

| Layer | Details | Output Shape |
|---|---|---|
| Conv2D | 3 → 32 channels, 4×4, stride 2, padding 1 | 32 × 32 × 32 |
| LeakyReLU | — | 32 × 32 × 32 |
| Conv2D | 32 → 64 channels, 4×4, stride 2, padding 1 | 64 × 16 × 16 |
| BatchNorm + LeakyReLU | — | 64 × 16 × 16 |
| Conv2D | 64 → 128 channels, 4×4, stride 2, padding 1 | 128 × 8 × 8 |
| BatchNorm + LeakyReLU | — | 128 × 8 × 8 |
| Flatten | — | 1 × 8192 |
| Fully Connected | — | 1 × 1 |
| Sigmoid Activation | — | 1 × 1 |

**Output:** Probability of image being real (near 1) or fake (near 0)

---

## 🔧 System Architecture

### Training Phase (Offline)

```
EuroSAT Dataset → Preprocessing (Resize, Normalize, Augmentation)
    → GAN Training (Generator ↔ Discriminator adversarial loop)
    → Best Model saved as best.pt
```

### Inference Phase (Online)

```
Upload Terrain Image
    → Preprocessing (Resize, Convert to RGB)
    → Terrain Analysis & Color Extraction (Extract Dominant Colors)
    → Load best.pt
    → Texture Generation (Generator + Random Noise z)
    → Pattern Synthesis & Fusion (Organic Regions + Extracted Colors)
    → Post-Processing (Smoothing, Edge Refinement, Color Adjustment)
    → Output: Downloadable Adaptive Camouflage Pattern
```

---

## ⚙️ Working Methodology

### Training Phase
1. Selected terrain images from the EuroSAT dataset are collected and preprocessed.
2. The DCGAN model is trained using these terrain images.
3. The Generator learns to create realistic terrain textures from random noise.
4. The Discriminator learns to classify real and fake images.
5. Both networks improve through adversarial training.
6. The best trained model is saved as `best.pt`.

### Deployment Phase
1. User uploads a terrain image through the Streamlit application.
2. The system analyzes the input image and resizes it.
3. Dominant terrain colors are extracted from the image.
4. The trained Generator produces a texture mask based on learned patterns.
5. Extracted colors and generated textures are combined via pattern synthesis & fusion.
6. Final adaptive camouflage pattern is produced as output and made available for download.

---

## 🧪 Training Details

| Parameter | Value |
|---|---|
| Model | DCGAN |
| Framework | PyTorch |
| Epochs | 220 |
| Latent Vector Size | 256 |
| Image Size | 64 × 64 |
| Batch Size | 128 |
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Beta1 | 0.5 |
| Beta2 | 0.999 |
| Loss Function | Binary Cross Entropy Loss |
| Device | GPU (Kaggle — NVIDIA Tesla T4) |

---

## 📊 Results

| Metric | Observation |
|---|---|
| Generator Loss | Stabilized around 0.8 |
| Discriminator Loss | Stabilized around 1.3 |
| Training Balance | Healthy Generator-Discriminator balance |
| Image Quality | Improved with increasing epochs |
| Texture Realism | Moderate to good |
| Final Camouflage Output | Terrain-adaptive and visually suitable |

The model successfully generates terrain-specific camouflage patterns. Sample outputs across terrain classes:

- **Forest** → Deep green adaptive pattern
- **Pasture** → Blue-grey textured pattern
- **Herbaceous Vegetation** → Sandy brown organic pattern
- **Residential** → Grey-blue urban pattern

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| Image Processing | OpenCV, NumPy |
| Visualization | Matplotlib |
| Deployment | Streamlit |
| Training Environment | Kaggle GPU (NVIDIA Tesla T4) |
| Dataset | EuroSAT (Sentinel-2 Satellite Data) |

---

## 📁 Project Structure

```
├── GAN_project_final.ipynb   # Training notebook
├── app.py                    # Streamlit deployment app
├── best.pt                   # Best saved GAN model weights
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/VrajPatel-16/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

### 4. Use the app
- Upload any terrain image (Forest, Pasture, River, Residential, etc.)
- The system extracts dominant colors and generates a GAN-based texture map
- The final adaptive camouflage pattern is displayed and available for download

> **Note:** To retrain the model, open `GAN_project_final.ipynb` on Kaggle with GPU enabled.

---

## 👥 Team

| Name | Roll No |
|---|---|
| Vraj Patel | 23070126147 |
| Yashwith Behara | 23070126151 |
| Palak Sharma | 23070126155 |

**Guided By:** Dr. Wasim Khan & Dr. Geetanjali Sharma

Symbiosis Institute of Technology, Pune
B.Tech — Artificial Intelligence and Machine Learning

---

## 📄 License

This project is for academic purposes. Feel free to fork and build upon it with attribution.
