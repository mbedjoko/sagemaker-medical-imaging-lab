import json
import numpy as np
import boto3

endpoint_name = "pytorch-inference-2026-08-26-13-00-47-521"

data = np.load("data/pneumoniamnist.npz")
test_images = data["test_images"][:10]
test_labels = data["test_labels"][:10].squeeze()

payload = {"instances": test_images.astype(float).tolist()}

runtime = boto3.client("sagemaker-runtime", region_name="eu-west-1")
response = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Body=json.dumps(payload),
)

result = json.loads(response["Body"].read())
print("Predicted:", result["predictions"])
print("Actual:  ", test_labels.tolist())
print("(0 = normal, 1 = pneumonia)")
