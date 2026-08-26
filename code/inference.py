import os
import json
import numpy as np
import torch

from train import SimpleCNN


def model_fn(model_dir):
    model = SimpleCNN()
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pth"), map_location="cpu"))
    model.eval()
    return model


def input_fn(request_body, content_type="application/json"):
    data = json.loads(request_body)
    arr = np.array(data["instances"], dtype=np.float32)  # shape (N, 28, 28)
    return torch.tensor(arr).unsqueeze(1) / 255.0


def predict_fn(input_data, model):
    with torch.no_grad():
        probs = torch.softmax(model(input_data), dim=1)
        preds = probs.argmax(dim=1)
    return {"predictions": preds.tolist(), "probabilities": probs.tolist()}


def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction), accept
