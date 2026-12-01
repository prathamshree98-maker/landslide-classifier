# Landslide Classification Using Multispectral Data

A deep-learning project that classifies multispectral remote-sensing images into **Landslide** and **No Landslide** categories using a modified ResNet18 model.

The model accepts 14-channel HDF5 imagery and is deployed through a Streamlit application.

**Live Demo:** https://landslide-classifier.streamlit.app

**GitHub:** https://github.com/prathamshree98-maker/landslide-classifier

## Features

- 14-channel multispectral image classification.
- Modified ResNet18 architecture with transfer learning.
- Custom PyTorch data pipeline for HDF5 images.
- Binary labels generated using segmentation masks.
- Streamlit interface for uploading HDF5 files and viewing predictions.

## Tech Stack

- Python
- PyTorch and Torchvision
- ResNet18
- NumPy
- HDF5 / h5py
- Streamlit

## Model Details

The original ResNet18 architecture expects three-channel RGB images. I modified its first convolutional layer to accept 14-channel multispectral input and changed the final classification layer to predict two classes.

The dataset contains image and mask data stored in HDF5 files. Masks are used to generate image-level labels. A mask pixel-sum threshold greater than 100 determines the positive landslide class.

**Classes:**
- `0` – No Landslide
- `1` – Landslide

**Reported training accuracy:** 92.5%

Note: This is training accuracy, not independent test accuracy.

## Project Structure

```text
landslide-classifier/
│
├── .devcontainer/
│   └── devcontainer.json
│
├── .gitignore
├── README.md
├── app.py
├── create_sample_h5.py
├── landslide_resnet18.pth
├── requirements.txt
└── test.h5
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/prathamshree98-maker/landslide-classifier.git
cd landslide-classifier
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Limitations

- The model performs image-level binary classification, not pixel-level segmentation.
- Input files must follow the expected 14-channel HDF5 format.
- Predictions are intended for demonstration and experimentation, not real-world landslide warning systems.

## Author

**Prathamshree Kumar**

GitHub: https://github.com/prathamshree98-maker
