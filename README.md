
# DeepSight AI
### Deepfake Image Detection and Investigation System

DeepSight AI is an AI-powered image investigation platform designed to detect potentially manipulated facial images using a deep learning model based on ResNet50.

The application provides image classification, prediction confidence, Grad-CAM explainability, investigation history, analytics, PDF reports, and a locally running AI assistant.

## Features

- Real and fake image classification.
- Multiple image uploads and batch analysis.
- Prediction confidence and probability scores.
- Grad-CAM heatmap visualization.
- Investigation history using SQLite.
- PDF investigation report generation.
- CSV export of investigation results.
- Analytics dashboard.
- Local AI assistant using Ollama and Qwen 2.5 1.5B.

## Technology Stack

- Python
- TensorFlow / Keras
- ResNet50
- Streamlit
- OpenCV
- NumPy
- Pandas
- SQLite
- ReportLab
- Ollama
- Qwen 2.5 1.5B

## Project Structure

    DeepSight-AI/
    ├── app.py
    ├── requirements.txt
    ├── data_dictionary.md
    ├── experiment_log.csv
    ├── src/
    ├── notebooks/
    │   └── deepsight_ai_model_training.ipynb
    ├── models/
    │   └── deepfake_detection_recovered.keras
    └── utils/
        ├── __init__.py
        ├── gradcam.py
        ├── database.py
        ├── pdf_report.py
        └── chatbot.py

## Installation

### 1. Clone the Repository

    git clone https://github.com/YOUR-USERNAME/DeepSight-AI.git

    cd DeepSight-AI

Replace YOUR-USERNAME with your GitHub username.

### 2. Create a Virtual Environment

    python -m venv venv

Activate it on Windows:

    venv\Scripts\activate

### 3. Install Dependencies

    pip install -r requirements.txt

### 4. Download the Trained Model

The trained model is provided separately through GitHub Releases because of its large file size.

1. Visit the [DeepSight AI Releases](../../releases/latest) page.
2. Download `deepfake_detection_recovered.keras`.
3. Place the downloaded file inside the `models` folder.

The application expects the following path:

    models/deepfake_detection_recovered.keras

### 5. Run the Application

    streamlit run app.py

The application will open in your browser.

## Quick Start Mode

For a quick demonstration:

1. Install the Python dependencies.
2. Download the trained model from GitHub Releases.
3. Place the model inside the `models` folder.
4. Run:

       streamlit run app.py

5. Open the Image Investigation page.
6. Upload JPG, JPEG, PNG, or WEBP images.
7. Click ANALYZE ALL IMAGES to view predictions and explanations.

The image detection features do not require the local chatbot service to be running.

## Local AI Assistant Setup

The AI Assistant uses Ollama with Qwen 2.5 1.5B.

1. Install Ollama from:

   https://ollama.com/

2. Download the model:

       ollama pull qwen2.5:1.5b

3. Ensure Ollama is running.
4. Open the AI Assistant page in DeepSight AI.

The chatbot runs locally through Ollama.

## Model Architecture

The project uses ResNet50 with ImageNet pretrained weights.

The classification architecture includes:

- ResNet50 feature extraction.
- Global Average Pooling.
- Dense layer with 128 neurons and ReLU activation.
- Dropout layer with a rate of 0.5.
- Final Dense layer with sigmoid activation.

Input image size: 128 × 128 × 3.

The model performs binary classification into REAL and FAKE categories.

## Dataset

The model was developed using facial images derived from the FaceForensics++ dataset.

The dataset contains two categories:

- Real images.
- Fake/manipulated images.

The dataset is not included in this repository.

Refer to `data_dictionary.md` for dataset information.

## Documentation

- `notebooks/`: Model training and experimentation notebook.
- `models/`: Location for the downloaded trained model.
- `src/`: Source code directory.
- `utils/`: Utility modules.
- `data_dictionary.md`: Dataset description and attributes.
- `experiment_log.csv`: Training experiment records.
- `requirements.txt`: Python dependencies.

## Important Note

DeepSight AI provides model-based predictions and visual explanations. Its predictions should not be treated as definitive proof that an image is authentic or manipulated.

## Author

**Syed Soban Ahmed Shah**

BS Artificial Intelligence

Institute of Management Sciences, Peshawar, Pakistan.
