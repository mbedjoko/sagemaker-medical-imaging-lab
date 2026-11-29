# SageMaker Medical Imaging Lab — Pneumonia Detection

Train a convolutional neural network to detect **pneumonia in chest X-rays** and deploy it as a real-time inference endpoint on **Amazon SageMaker**.

The model is trained on [PneumoniaMNIST](https://medmnist.com/) (28×28 grayscale chest X-rays from the MedMNIST collection). It is a binary classifier: `0 = normal`, `1 = pneumonia`.

## Workflow

```
data/pneumoniamnist.npz ──► S3 ──► SageMaker training job (PyTorch) ──► model.tar.gz in S3
                                                                            │
                         predict.py ◄── real-time endpoint ◄── deploy_endpoint.py
```

| Step | Script | What it does |
|---|---|---|
| 1. Train | `launch_training.py` | Uploads the dataset to S3 and runs a PyTorch 2.1 training job on `ml.m5.large` (5 epochs, batch 64, lr 1e-3) |
| 2. Deploy | `deploy_endpoint.py` | Creates a `PyTorchModel` from the trained artifact and deploys it to an `ml.c4.2xlarge` endpoint |
| 3. Predict | `predict.py` | Sends 10 test images to the endpoint and prints predicted vs. actual labels |

## Model

`code/train.py` defines a small CNN:

```
Conv(1→16, 3×3) → ReLU → MaxPool
Conv(16→32, 3×3) → ReLU → MaxPool
Flatten → Linear(1568→64) → ReLU → Linear(64→2)
```

It is trained with Adam and cross-entropy loss, and reports validation accuracy after each epoch. `code/inference.py` implements the SageMaker handlers (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) and returns the softmax argmax as a JSON list.

## Prerequisites

- An AWS account with SageMaker access, and credentials configured (`aws configure`)
- An IAM role SageMaker can assume (trust policy in `trust-policy.json`) with access to your S3 bucket
- Python 3.10+, with `pip install sagemaker boto3 numpy`

## Usage

1. Edit `role` and `bucket` in `launch_training.py` and `deploy_endpoint.py` to match your account.
2. Train:
   ```bash
   python launch_training.py
   ```
   The script prints the model artifact's S3 location when it finishes.
3. Copy that artifact to `s3://<bucket>/model/model.tar.gz`, or change `model_s3_uri` in `deploy_endpoint.py`. Then deploy:
   ```bash
   python deploy_endpoint.py
   ```
4. Put the printed endpoint name in `predict.py` (region `eu-west-1` by default) and run it:
   ```bash
   python predict.py
   ```

> **Cost:** a running endpoint is billed by the hour. Delete it when you're done, either in the SageMaker console or with `predictor.delete_endpoint()`.

## Project structure

```
code/train.py          training script (runs inside the SageMaker container)
code/inference.py      inference handlers for the endpoint
launch_training.py     starts the training job
deploy_endpoint.py     deploys the trained model
predict.py             calls the endpoint with test images
trust-policy.json      IAM trust policy for the SageMaker role
data/                  PneumoniaMNIST dataset (.npz)
.github/workflows/     CI: flake8 lint of code/
```
