# Data Dictionary — DeepSight AI

## 1. Dataset Overview

DeepSight AI uses image data derived from the FaceForensics++ dataset for binary deepfake image classification.

The dataset contains two classes:

- **Real:** Authentic facial images extracted from original videos.
- **Fake:** Manipulated facial images generated using deepfake techniques.

## 2. Dataset Classes

| Class | Description | Label |
|---|---|---|
| Real | Authentic facial images | 1 |
| Fake | Manipulated facial images | 0 |

## 3. Image Properties

| Attribute | Description |
|---|---|
| Data type | Image |
| Image format | JPEG |
| Color channels | RGB (3 channels) |
| Image dimensions | 128 × 128 pixels |
| Input shape | 128 × 128 × 3 |
| Preprocessing | ResNet50 preprocessing function |
| Task | Binary classification |

## 4. Dataset Organization

The dataset is organized into training and testing directories:

    dataset/
    ├── train/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/

## 5. Data Preprocessing

1. Extract facial frames from videos.
2. Resize images to 128 × 128 pixels.
3. Convert images into RGB format.
4. Organize images into real and fake classes.
5. Apply ResNet50 preprocessing.

## 6. Model Output

The model produces a sigmoid probability between 0 and 1.

- Values at or above 0.5 are classified as Real.
- Values below 0.5 are classified as Fake.

## 7. Data Usage

The dataset is used for training, validation, testing, and evaluating the deepfake detection model.
