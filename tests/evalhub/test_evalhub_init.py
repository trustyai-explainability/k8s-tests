"""Verify the EvalHub test-data size limit from CR to benchmark staging."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import yaml
from kubernetes import client
from kubernetes.dynamic import DynamicClient
from kubernetes.utils.quantity import parse_quantity

from utilities.evalhub import (
    CONDITION_READY,
    EVALHUB_API_GROUP,
    EVALHUB_DATABASE_BACKEND,
    EVALHUB_KIND,
    EVALHUB_NAME,
    EVALHUB_SERVICE_PORT,
    EVALHUB_TENANT_LABEL_KEY,
    EVALHUB_TENANT_LABEL_VALUE,
    WAIT_INTERVAL,
    api_headers,
    create_namespace,
    create_tenant_identity,
    delete_job,
    grant_tenant_job_access,
    instance_tls_cert,
    read_evalhub,
    read_job,
    release_namespace,
    seed_instance_tls,
    seed_tenant_ca,
    submit_job,
    wait_for_evalhub_condition,
    wait_for_job,
    wait_for_rollout,
)
from utilities.kube import keep_resources, mint_token
from utilities.model import ModelEndpoint, ensure_model_credentials
from utilities.portforward import allocate_local_ports, port_forward, release_local_ports
from utilities.release import release

LOGGER = logging.getLogger(__name__)

pytestmark = pytest.mark.evalhub
SIZE_LIMIT = "1Gi"


@pytest.fixture(scope="module")
def sized_instance(
    core_client: client.CoreV1Api,
    apps_client: client.AppsV1Api,
    dynamic_client: DynamicClient,
    trustyai_module: dict[str, Any] | None,
) -> Iterator[str]:
    """Own an instance so setting the size limit does not roll the shared deployment."""
    namespace = create_namespace(core_client, f"trustyai-size-limit-{uuid.uuid4().hex[:6]}")
    try:
        seed_instance_tls(core_client, EVALHUB_NAME, namespace)
        resource = dynamic_client.resources.get(api_version=f"{EVALHUB_API_GROUP}/v1", kind=EVALHUB_KIND)
        resource.create(
            namespace=namespace,
            body={
                "apiVersion": f"{EVALHUB_API_GROUP}/v1",
                "kind": EVALHUB_KIND,
                "metadata": {"name": EVALHUB_NAME, "namespace": namespace},
                "spec": {
                    "replicas": 1,
                    "database": {"type": EVALHUB_DATABASE_BACKEND},
                    "init": {"testDataSizeLimit": SIZE_LIMIT},
                },
            },
        )
        wait_for_evalhub_condition(dynamic_client, "v1", EVALHUB_NAME, namespace, CONDITION_READY)
        wait_for_rollout(apps_client, EVALHUB_NAME, namespace, core_client=core_client)
        yield namespace
    finally:
        release_namespace(core_client, namespace)


@release(min="3.7")
def test_evalhub_deploys_with_test_data_size_limit(
    sized_instance: str,
    dynamic_client: DynamicClient,
    apps_client: client.AppsV1Api,
    core_client: client.CoreV1Api,
) -> None:
    instance = read_evalhub(dynamic_client, "v1", EVALHUB_NAME, sized_instance)
    assert instance["spec"]["init"]["testDataSizeLimit"] == SIZE_LIMIT

    deployment = apps_client.read_namespaced_deployment(EVALHUB_NAME, sized_instance)
    config_volume = next(volume for volume in deployment.spec.template.spec.volumes if volume.name == "evalhub-config")
    config_map = core_client.read_namespaced_config_map(config_volume.config_map.name, sized_instance)
    config = yaml.safe_load(config_map.data["config.yaml"])
    assert config["service"]["init"]["test_data_size_limit"] == SIZE_LIMIT


@release(min="3.7")
@pytest.mark.benchmark
def test_adapter_benchmark_uses_test_data_size_limit(
    sized_instance: str,
    core_client: client.CoreV1Api,
    kube_context: str,
    model_endpoint: ModelEndpoint,
) -> None:
    tenant = create_namespace(
        core_client,
        f"trustyai-size-limit-tenant-{uuid.uuid4().hex[:6]}",
        labels={EVALHUB_TENANT_LABEL_KEY: EVALHUB_TENANT_LABEL_VALUE},
    )
    try:
        rbac = client.RbacAuthorizationV1Api(core_client.api_client)
        # Bind the job and ConfigMap roles directly. Other instances can rewrite the operator bindings.
        grant_tenant_job_access(rbac, tenant, sized_instance)
        seed_tenant_ca(core_client, tenant, instance_tls_cert(core_client, sized_instance))
        identity = create_tenant_identity(core_client, rbac, tenant)
        headers = api_headers(mint_token(kube_context, tenant, identity), tenant)
        model: dict[str, Any] = {"url": model_endpoint.url, "name": model_endpoint.name}
        if model_endpoint.auth_secret_name and model_endpoint.credential:
            model["auth"] = {
                "secret_ref": ensure_model_credentials(
                    core_client, tenant, model_endpoint.auth_secret_name, model_endpoint.credential
                )
            }
        payload = {
            "name": "test-data-size-limit",
            "model": model,
            "benchmarks": [
                {
                    "id": "arc_easy",
                    "provider_id": "lm_evaluation_harness",
                    "parameters": {"num_examples": 1},
                    # A small checkout exercises staging while ARC Easy uses its normal dataset.
                    "test_data_ref": {"git": {"url": "https://github.com/octocat/Hello-World.git", "ref": "master"}},
                }
            ],
        }
        (local_port,) = allocate_local_ports(18449)
        try:
            with port_forward(
                kube_context,
                sized_instance,
                f"service/{EVALHUB_NAME}",
                local_port,
                EVALHUB_SERVICE_PORT,
                scheme="https",
            ) as base_url:
                job_id = submit_job(base_url, headers, payload)["resource"]["id"]
                try:
                    batch = client.BatchV1Api(core_client.api_client)
                    deadline = time.monotonic() + 120
                    while True:
                        jobs = batch.list_namespaced_job(tenant, label_selector=f"job_id={job_id}").items
                        if jobs:
                            break
                        status = read_job(base_url, headers, job_id)["status"]
                        assert status["state"] not in ("failed", "cancelled"), status
                        if time.monotonic() >= deadline:
                            pytest.fail(f"evaluation {job_id} did not create a Kubernetes Job in {tenant}")
                        time.sleep(WAIT_INTERVAL)

                    assert len(jobs) == 1
                    pod = jobs[0].spec.template.spec
                    volume = next(volume for volume in pod.volumes if volume.name == "test-data")
                    assert parse_quantity(volume.empty_dir.size_limit) == parse_quantity(SIZE_LIMIT)
                    staging_init = next(
                        container
                        for container in pod.init_containers
                        if any(mount.name == volume.name for mount in container.volume_mounts or [])
                    )
                    assert parse_quantity(staging_init.resources.requests["ephemeral-storage"]) == parse_quantity(
                        SIZE_LIMIT
                    )
                    result = wait_for_job(base_url, headers, job_id, timeout=900)
                    assert result["status"]["state"] == "completed", result["status"]
                finally:
                    if keep_resources():
                        LOGGER.warning("Keeping EvalHub job %s and its pod in %s", job_id, tenant)
                    else:
                        delete_job(base_url, headers, job_id)
        finally:
            release_local_ports(local_port)
    finally:
        release_namespace(core_client, tenant)
