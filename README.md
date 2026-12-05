# Dawn Akwumakwuhie's Computer Vision Coursework - Alzheimer's Disease Classification Using MRI Images

## Project Overview

This project investigates the usage of deep learning techniques to classify brain MRI scans into four dementia categories. A baseline Convolutional Neural Network (CNN) was developed, alongside 10 modified versions using different image preprocessing, class imbalance handling and transfer learning techniques to determine which approach achieved the best classification performance.

## Dataset

The [Falah/Alzheimer_MRI dataset](https://huggingface.co/datasets/Falah/Alzheimer_MRI) was obtained from Hugging Face and contains 6,400 MRI images with a resolution of 128 × 128 pixels across four categories:

- Non-Demented
-  Very Mild Demented
-  Mild Demented
- Moderate Demented

## Methodology

The investigation includes:

1. Data exploration and image preprocessing.
2. Baseline CNN development.
3. Image enhancement using CLAHE.
4. Mild and strong data augmentation.
5. Class weighting and Focal Loss.
6. Transfer learning and fine tuning using DenseNet121 and ResNet50.
7. Model performance evaluation and comparison.
8. Model interpretability using Grad-CAM.
9. Comparison with published research by Lan et al. (2026).

## Requirements

The project was developed using Python in Google Colab. The main libraries required are:

1. TensorFlow and Keras
2. NumPy
3. Pandas
4. Matplotlib
5. Seaborn
6. OpenCV
7. Scikit-learn
8. Pillow
9. Hugging Face Datasets
10. PyArrow

## How to Run

1. Download the Jupyter Notebook (`.ipynb`) from this repository.
2. Open the notebook using Google Colab.
3. Ensure the required libraries are installed.
4. Execute the notebook cells sequentially.

The dataset downloads automatically, and all results—including trained models, training logs, and test scores—are saved to the "experiment_outputs" folder.

## Results

The baseline CNN achieved the strongest overall classification performance:

- Validation Accuracy = 96.88%
- Test Accuracy = 96.17% 
- Macro F1 Score = 94.94% 
- Test Classification Error = 3.83% 

Full results, comparisons, and discussions are inside the notebook.
