# CodeAlpha_Tasks
# CodeAlpha Machine Learning Tasks

This repository includes my completed projects for the CodeAlpha Machine Learning Internship.

## Completed Tasks

| Task   | Project                              |
| ------ | ------------------------------------ |
| Task 3 | Handwritten Character Recognition    |
| Task 4 | Disease Prediction from Medical Data |

---

## Task 3: Handwritten Character Recognition

### Overview

This project is about recognizing handwritten digits using a deep learning model.
I used the MNIST dataset, which contains images of handwritten numbers from 0 to 9.

The goal is to train a model that can look at a handwritten digit image and predict the correct number.

### Dataset

The dataset used is **MNIST**.
It contains grayscale images with a size of 28x28 pixels.

### Steps

The notebook includes the following steps:

* Loading the MNIST dataset
* Displaying some sample images
* Reshaping and normalizing the images
* Encoding the labels
* Building a CNN model
* Training the model
* Evaluating the model
* Testing predictions on sample images
* Saving the trained model

### Model

I used a Convolutional Neural Network because it works well with image classification problems.

The model includes convolution layers, pooling layers, dense layers, and a final softmax layer for classification.

### Files

* `handwritten_character_recognition_task3.ipynb`
* `handwritten_digit_recognition_model.h5`

### Tools Used

* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
* Jupyter Notebook

---

## Task 4: Disease Prediction from Medical Data

### Overview

This project is submitted for **Task 4: Disease Prediction from Medical Data**.

The project focuses on skin lesion screening using medical image data.
The model predicts whether a skin lesion image looks more like:

* Nevus-like / low-risk
* Suspicious / non-nevus-like

Although the task examples mention structured medical data, this project uses medical images as the input data.

### Objective

The objective is to build a model that can support early screening of skin lesions from images.

The project is not meant to replace a doctor, but it can be used as a screening-support tool.

### Dataset

The project uses skin lesion images for binary classification.

### Steps

The project includes:

* Preparing the skin lesion image dataset
* Preprocessing the images
* Applying image transformations
* Building and training the model
* Evaluating the model
* Saving the final model
* Creating a Gradio app for testing
* Deploying the app using Modal
* Generating a PDF report for the prediction result

### Model

I used **MobileNetV2** for the image classification model.

The model was adjusted for binary classification to classify skin lesion images as low-risk or suspicious.

### Features

* Image upload
* Prediction probabilities
* Low-risk, suspicious, or uncertain result
* Doctor Mode with selected symptoms
* Generated report
* PDF report download
* Modal deployment
* Gradio interface

### Files

* `neural_skin_cancer_project.ipynb`
* `modal_app.py`
* `best_model_final.pth`

### Tools Used

* Python
* PyTorch
* Torchvision
* MobileNetV2
* Gradio
* Modal
* FastAPI
* ReportLab
* NumPy
* PIL

### Note

This project is only for educational and screening-support purposes.
It is not a medical diagnosis and should not replace a dermatologist.

---

## Repository Files

| File                                            | Description                    |
| ----------------------------------------------- | ------------------------------ |
| `README.md`                                     | Project description            |
| `handwritten_character_recognition_task3.ipynb` | Task 3 notebook                |
| `handwritten_digit_recognition_model.h5`        | Saved model for Task 3         |
| `neural_skin_cancer_project.ipynb`              | Task 4 notebook                |
| `modal_app.py`                                  | Deployment file for Task 4     |
| `best_model_final.pth`                          | Saved model weights for Task 4 |

---

## How to Run

### Task 3

Open the notebook:

`handwritten_character_recognition_task3.ipynb`

Then run all cells to train and test the handwritten digit recognition model.

### Task 4

Open the notebook:

`neural_skin_cancer_project.ipynb`

To run the deployed app, use:

`modal_app.py`

Make sure the model file `best_model_final.pth` is available in the same project.

---

## Author

Nour Shafie

CodeAlpha Machine Learning Internship
