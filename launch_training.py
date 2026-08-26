import os
import sagemaker
from sagemaker.pytorch import PyTorch

role = "arn:aws:iam::699167785446:role/SageMakerLabRole"
bucket = "sagemaker-lab-699167785446"

session = sagemaker.Session()

local_data_path = os.path.join(os.path.dirname(__file__), "data", "pneumoniamnist.npz")
data_s3_uri = session.upload_data(path=local_data_path, bucket=bucket, key_prefix="data")
print("Uploaded training data to:", data_s3_uri)

estimator = PyTorch(
    entry_point="train.py",
    source_dir="code",
    role=role,
    framework_version="2.1",
    py_version="py310",
    instance_count=1,
    instance_type="ml.m5.large",
    hyperparameters={"epochs": 5, "batch-size": 64, "lr": 0.001},
    sagemaker_session=session,
)

estimator.fit({"train": data_s3_uri})

print("Model artifact location:", estimator.model_data)
