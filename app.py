import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the trained model and fitted scaler from the repository root.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.joblib"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.joblib"))


@app.route("/", methods=["GET"])
def home():
    # Render the browser interface instead of returning a JSON status message.
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Breast Cancer Detection API is running."})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or "features" not in data:
            return jsonify({"error": "Send JSON with a 'features' array containing exactly 30 numbers."}), 400

        features = np.asarray(data["features"], dtype=float)
        if features.ndim != 1 or features.size != 30:
            return jsonify({"error": "Expected exactly 30 numerical feature values."}), 400
        if not np.isfinite(features).all():
            return jsonify({"error": "All feature values must be finite numbers."}), 400

        features_scaled = scaler.transform(features.reshape(1, -1))
        prediction = int(model.predict(features_scaled)[0])
        probabilities = model.predict_proba(features_scaled)[0]
        class_index = list(model.classes_).index(prediction)
        probability = float(probabilities[class_index])
        target_name = "Benign" if prediction == 1 else "Malignant"

        return jsonify({
            "prediction": prediction,
            "class_name": target_name,
            "confidence": probability
        })
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the server logs for details."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
