# CIFAR-10 Linear Classifier Web App

## Project overview
This is a beginner-friendly image classification project that uses:
- CIFAR-10 as the dataset
- a true linear classifier (multinomial logistic regression)
- FastAPI for the backend
- simple HTML/CSS/JavaScript for the frontend

You can train the model locally, start a web app, upload an image, and see the predicted class with probabilities.

## Tech stack
- Python
- FastAPI
- scikit-learn (`LogisticRegression`)
- NumPy
- Pillow
- TorchVision (for CIFAR-10 download/loading)
- Vanilla HTML/CSS/JavaScript

## Dataset
- Dataset: CIFAR-10
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Image size: 32x32 RGB

## How to train
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run training:
   ```bash
   python train.py
   ```

Training will:
- download CIFAR-10 to `data/`
- flatten each image into a 1D vector
- normalize pixels to `[0, 1]`
- train multinomial logistic regression
- evaluate on the CIFAR-10 test split
- print test accuracy
- save model to `models/cifar10_logreg.joblib`
- save label names to `models/label_names.json`

## How to run the web app
After training is complete:

1. Start the app (single command):
   ```bash
   python app.py
   ```
2. Open `http://127.0.0.1:8000` in your browser.
3. Upload an image and click **Predict**.

## Project structure
- `app.py`: FastAPI routes (`GET /` and `POST /predict`) and app startup.
- `train.py`: training pipeline and model saving.
- `predict.py`: model loading and inference for uploaded images.
- `preprocessing.py`: shared flatten + normalize preprocessing.
- `templates/index.html`: simple upload page UI.
- `static/main.js`: frontend upload, preview, API call, and result rendering.
- `static/style.css`: basic styling.
- `models/`: saved model artifacts.

## Example output description
When you upload an image and run prediction:
- the page shows an image preview
- it prints the top predicted class (for example, `Class: ship`)
- it lists all 10 class probabilities as percentages
- probabilities are sorted from highest to lowest
- it shows clear errors if the file is unsupported or prediction fails

## Future improvements
- Better model
- Deployment
- Drag-and-drop upload
- Probability bar chart
