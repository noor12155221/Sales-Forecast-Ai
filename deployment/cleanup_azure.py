"""
Azure ML Resource Cleanup Script for Rossmann Demand Forecasting.

Safely deletes the deployed Batch Endpoint and auto-scaling CPU Compute Cluster
to preserve Azure for Students credits while keeping the workspace, registered
model metadata, and job execution history intact.
"""

import os
from pathlib import Path
from azure.ai.ml import MLClient
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import InteractiveBrowserCredential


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


def cleanup_azure_resources() -> None:
    """Delete active batch endpoint and compute cluster resources."""
    ml_client = get_ml_client()
    print(f"[1/3] Connected to Azure ML Workspace: {ml_client.workspace_name}")

    endpoint_name = "rossmann-demand-batch-ep"
    compute_name = "cpu-batch-cluster"

    # 1. Delete the Batch Endpoint (automatically removes child deployments)
    try:
        ml_client.batch_endpoints.get(endpoint_name)
        print(f"[2/3] Deleting Batch Endpoint '{endpoint_name}'...")
        ml_client.batch_endpoints.begin_delete(name=endpoint_name).result()
        print(f"      Batch Endpoint '{endpoint_name}' deleted successfully.")
    except ResourceNotFoundError:
        print(
            f"[2/3] Batch Endpoint '{endpoint_name}' was already deleted or not found."
        )

    # 2. Delete the Compute Cluster
    try:
        ml_client.compute.get(compute_name)
        print(f"[3/3] Deleting Compute Cluster '{compute_name}'...")
        ml_client.compute.begin_delete(name=compute_name).result()
        print(f"      Compute Cluster '{compute_name}' deleted successfully.")
    except ResourceNotFoundError:
        print(
            f"[3/3] Compute Cluster '{compute_name}' was already deleted or not found."
        )

    print(
        "\nCleanup complete! Workspace history is preserved with zero active compute cost."
    )


if __name__ == "__main__":
    cleanup_azure_resources()
