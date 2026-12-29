# Breast Cancer Classification API

This is a lightweight REST API built with **Flask** that serves a **Logistic Regression** model (trained using `scikit-learn` on the Breast Cancer Wisconsin dataset) to classify breast cancer tumors as **Benign** or **Malignant**.

## Repository Structure

Ensure your GitHub repository contains the following files at the root level:
- `app.py`: The main Flask application containing the web service logic.
- `requirements.txt`: The Python library dependencies for Render.
- `model.joblib`: The trained scikit-learn Logistic Regression model.
- `scaler.joblib`: The fitted StandardScaler object used to normalize the feature vectors.
- `README.md`: Project documentation.

## Deployment on Render

Follow these steps to deploy this repository live on Render:

1. Sign in to [Render](https://render.com/).
2. Click **New +** at the top right and select **Web Service**.
3. Connect your GitHub account and choose this repository.
4. Configure your Web Service deployment with these settings:
   - **Name**: `breast-cancer-detector` (or any custom name)
   - **Language/Runtime**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Click **Deploy Web Service**.

## How to Test the API

Once deployed, you can interact with your live endpoint using `curl` or tools like Postman.

### 1. Base Endpoint (GET)
- **URL**: `https://<your-render-app-name>.onrender.com/`
- **Response**:
```json
{
  "message": "Breast Cancer Detection API is running! Send a POST request to /predict with feature values."
}
```

### 2. Prediction Endpoint (POST)
- **URL**: `https://<your-render-app-name>.onrender.com/predict`
- **Request Payload** (Must contain exactly 30 numerical features corresponding to the Breast Cancer dataset):
```json
{
  "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```
- **Response**:
```json
{
  "class_name": "Malignant",
  "confidence": 0.9998103,
  "prediction": 0
}
```