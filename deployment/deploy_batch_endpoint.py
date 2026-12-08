"""
Azure ML SDK v2 Deployment Script for Rossmann Batch Forecasting Endpoint.

Automates the end-to-end cloud deployment workflow:
1. Connects to the Azure ML Workspace via config.json.
2. Provisions an auto-scaling CPU compute cluster (scales down to 0 nodes when idle).
3. Registers the serialized XGBoost champion model bundle.
4. Creates a Batch Endpoint and deploys the scoring pipeline.
5. Invokes a batch scoring job on the 42-day test feature dataset and streams logs.
"""

import os
from pathlib import Path
from azure.ai.ml import Input, MLClient
from azure.ai.ml.constants import AssetTypes, BatchDeploymentOutputAction
from azure.ai.ml.entities import (
    AmlCompute,
    BatchDeployment,
    BatchEndpoint,
    CodeConfiguration,
    Environment,
    Model,
    ModelBatchDeployment,
    ModelBatchDeploymentSettings,
)
from azure.identity import DefaultAzureCredential, InteractiveBrowserCredential


def get_ml_client() -> MLClient:
    """Authenticate via browser popup and connect to the Azure ML Workspace."""
    credential = InteractiveBrowserCredential()
    if Path("config.json").exists():
        return MLClient.from_config(credential=credential)

    return MLClient(
        credential=credential,
        subscription_id=os.environ["AZURE_SUBSCRIPTION_ID"],
        resource_group_name=os.environ["AZURE_RESOURCE_GROUP"],
        workspace_name=os.environ["AZURE_WORKSPACE_NAME"],
    )


def deploy_and_invoke_batch_endpoint() -> None:
    """Provision compute, register model, deploy batch endpoint, and run inference."""
    ml_client = get_ml_client()
    print(f"[1/5] Connected to Azure ML Workspace: {ml_client.workspace_name}")

    # 1. Provision an auto-scaling 2-vCPU cluster (scales to 0 nodes after 120s idle)
    compute_name = "cpu-batch-cluster"
    try:
        ml_client.compute.get(compute_name)
        print(f"[2/5] Using existing compute cluster: {compute_name}")
    except Exception:
        print(
            f"[2/5] Creating auto-scaling compute cluster: {compute_name} (Standard_DS2_v2)..."
        )
        compute_cluster = AmlCompute(
            name=compute_name,
            type="amlcompute",
            size="Standard_DS2_v2",
            min_instances=0,
            max_instances=1,
            idle_time_before_scale_down=120,
        )
        ml_client.compute.begin_create_or_update(compute_cluster).result()
        print(f"      Compute cluster '{compute_name}' created successfully.")

    # 2. Register the champion XGBoost model bundle
    registered_model = ml_client.models.create_or_update(
        Model(
            path="models/champion_model_bundle.joblib",
            name="rossmann-xgboost-forecaster",
            description="Champion XGBoost Regressor for 42-day Rossmann retail demand forecasting.",
            type=AssetTypes.CUSTOM_MODEL,
        )
    )
    print(
        f"[3/5] Registered model: {registered_model.name} (version {registered_model.version})"
    )

    # 3. Create or update the Batch Endpoint
    endpoint_name = "rossmann-demand-batch-ep"
    endpoint = BatchEndpoint(
        name=endpoint_name,
        description="Batch inference endpoint for 42-day store demand forecasting.",
    )
    ml_client.batch_endpoints.begin_create_or_update(endpoint).result()

    # 4. Build environment and deploy the Batch Deployment
    batch_env = Environment(
        name="rossmann-xgboost-batch-env",
        description="Conda environment for Rossmann XGBoost batch scoring.",
        conda_file="deployment/conda.yaml",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
    )

    deployment = ModelBatchDeployment(
        name="xgboost-batch-v1",
        description="Batch deployment using XGBoost champion model.",
        endpoint_name=endpoint_name,
        model=registered_model,
        environment=batch_env,
        code_configuration=CodeConfiguration(
            code="deployment",
            scoring_script="batch_score.py",
        ),
        compute=compute_name,
        settings=ModelBatchDeploymentSettings(
            mini_batch_size=1,
            instance_count=1,
            max_concurrency_per_instance=2,
            output_action=BatchDeploymentOutputAction.APPEND_ROW,
            output_file_name="predictions.csv",
        ),
    )
    print(
        "[4/5] Deploying batch endpoint (building Docker image on first run, ~5-8 mins)..."
    )
    ml_client.batch_deployments.begin_create_or_update(deployment).result()

    # Route 100% of batch endpoint traffic to this deployment
    endpoint = ml_client.batch_endpoints.get(endpoint_name)
    endpoint.defaults.deployment_name = deployment.name
    ml_client.batch_endpoints.begin_create_or_update(endpoint).result()
    print(
        f"      Deployment '{deployment.name}' is live on endpoint '{endpoint_name}'."
    )

    # 5. Submit a batch scoring job on the 42-day test feature dataset
    batch_input = Input(
        type=AssetTypes.URI_FILE, path="data/features/test_features.csv"
    )
    job = ml_client.batch_endpoints.invoke(
        endpoint_name=endpoint_name,
        input=batch_input,
    )
    print(f"[5/5] Batch scoring job submitted! Job Name: {job.name}")
    print("      Streaming job status until completion...")
    ml_client.jobs.stream(job.name)
    print(
        "\nBatch scoring job completed! Download 'predictions.csv' from Azure ML Studio."
    )


if __name__ == "__main__":
    deploy_and_invoke_batch_endpoint()
