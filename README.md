
# Polyp Segmentation and Morphological Analysis System

## 0. Introduction
This project focuses on building an automated system to accurately segment polyp regions from endoscopic images and calculate relevant morphological parameters. By analyzing polyp morphology, the system provides insights into the severity of the condition and visualizes the results to assist medical professionals in diagnosis and observation.

* **Key Contribution:** We apply and improve U-Net based architectures and their variants to enhance segmentation accuracy.

## 1. Segmentation Model Results
The performance metrics for our implemented U-Net variants are summarized below:

| Model | Dice | IoU | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| U-Net | 0.8667 | 0.7841 | 0.8673 | 0.9042 |
| ResUNet | 0.8427 | 0.7588 | 0.8709 | 0.8765 |
| U-Net++ | 0.8983 | 0.8153 | 0.9065 | 0.8902 |
| Attention U-Net + EfficientNet-B5 | 0.9175 | 0.8662 | 0.9263 | 0.9316 |
| **U-Net++ + EfficientNet-B5** | **0.9243** | **0.8721** | **0.9326** | **0.9338** |

## 2. Cross-Test Results (No Retraining)
To evaluate the generalization capability of our models, we performed cross-dataset testing without retraining:

| Model | Dice | IoU | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| U-Net | 0.7507 | 0.6638 | 0.7994 | 0.7858 |
| ResUNet | 0.7028 | 0.6183 | 0.7721 | 0.7212 |
| U-Net++ | 0.8187 | 0.6931 | 0.8959 | 0.7538 |
| Attention U-Net + EfficientNet-B5 | 0.8679 | 0.7993 | 0.9078 | 0.8627 |
| **U-Net++ + EfficientNet-B5** | **0.8615** | **0.7902** | **0.9101** | **0.8580** |

## 3. Comparison with State-of-the-Art CNN Methods
Our proposed method achieved competitive results on the **Kvasir-SEG** dataset compared to existing state-of-the-art architectures:

| Model | Dice (%) ↑ | IoU (%) ↑ |
| :--- | :--- | :--- |
| PraNet | 89.80 | 84.00 |
| HarDNet-MSEG | 90.40 | 84.80 |
| Focus U-Net | 91.00 | 84.50 |
| UACANet-L | 91.20 | 85.90 |
| **Ours (U-Net++ + EfficientNet-B5)** | **92.43** | **87.21** |

## 4. Visual Results
The following images demonstrate the effectiveness of our segmentation system:

![Result 1](Resulft/kq1.png)
*Figure 1: Sample segmentation result 1.*

![Result 2](Resulft/Kq2.png)
*Figure 2: Sample segmentation result 2.*
