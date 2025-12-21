from flask import Flask, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import base64


# Define TinyVGG architecture (must match your trained model)
class TinyVGG(nn.Module):
    def __init__(self, input_shape=3, hidden_units=10, output_shape=10):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(hidden_units * 16 * 16, output_shape)
        )

    def forward(self, x):
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


app = Flask(__name__)

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint = torch.load("tinyvgg.pth", map_location=device)

# Extract config if available
if isinstance(checkpoint, dict) and "config" in checkpoint:
    config = checkpoint["config"]
    model = TinyVGG(
        input_shape=config.get("input_shape", 3),
        hidden_units=config.get("hidden_units", 10),
        output_shape=config.get("output_shape", 10),
    )
    model.load_state_dict(checkpoint["state_dict"])
    num_classes = config.get("output_shape", 10)
else:
    # Fallback to default config
    model = TinyVGG(input_shape=3, hidden_units=10, output_shape=10)
    model.load_state_dict(checkpoint)
    num_classes = 10

model.to(device)
model.eval()

# Define image preprocessing (must match training transform)
transform = transforms.Compose(
    [
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        # NO normalization - matching your training setup
    ]
)

# Class names (update based on your dataset)
# Dynamically generate class names based on num_classes
class_names = ["NORMAL", "PNEUMONIA"]
# Or manually set your class names:
# class_names = ['non_diseased', 'diseased']  # Update with your actual class names


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": True})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Check if image is in request
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        # Read and process image
        img_file = request.files["image"]
        img = Image.open(io.BytesIO(img_file.read())).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device) # type: ignore

        # Make prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item() # type: ignore

        return jsonify(
            {
                "predicted_class": class_names[predicted_class], # type: ignore
                "class_index": predicted_class,
                "confidence": float(confidence),
                "all_probabilities": {
                    class_names[i]: float(probabilities[0][i])
                    for i in range(len(class_names))
                },
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    try:
        data = request.get_json()
        if "image" not in data:
            return jsonify({"error": "No image data provided"}), 400

        # Decode base64 image
        img_data = base64.b64decode(data["image"])
        img = Image.open(io.BytesIO(img_data)).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device) # type: ignore

        # Make prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item() # type: ignore

        return jsonify(
            {
                "predicted_class": class_names[predicted_class], # type: ignore
                "class_index": predicted_class,
                "confidence": float(confidence),
                "all_probabilities": {
                    class_names[i]: float(probabilities[0][i])
                    for i in range(len(class_names))
                },
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
