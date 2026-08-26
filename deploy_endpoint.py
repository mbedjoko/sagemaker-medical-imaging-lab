import sagemaker
from sagemaker.pytorch import PyTorchModel

role = "arn:aws:iam::699167785446:role/SageMakerLabRole"
bucket = "sagemaker-lab-699167785446"
model_s3_uri = f"s3://{bucket}/model/model.tar.gz"

session = sagemaker.Session()

pytorch_model = PyTorchModel(
    model_data=model_s3_uri,
    role=role,
    entry_point="inference.py",
    source_dir="code",
    framework_version="2.1",
    py_version="py310",
    sagemaker_session=session,
)

predictor = pytorch_model.deploy(
    initial_instance_count=1,
    instance_type="ml.c4.2xlarge",
)

print("Endpoint name:", predictor.endpoint_name)
