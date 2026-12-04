"""The probe-port check: the names it reads, what it accepts, and what it fails.

The check only earns its place if a probe that targets a port the container does not
declare makes it fail, so the failing cases are the important ones here: a misspelt
probe name or a skipped handler would turn every case into a pass.
"""

from __future__ import annotations

import pytest
from kubernetes import client

from utilities.kube import PORT_PROBES, assert_probe_ports_declared, probe_port_targets

HEALTH = [{"container_port": 8081, "name": "health", "protocol": "TCP"}]
METRICS = [{"container_port": 8443, "name": "metrics", "protocol": "TCP"}]


def _deployment(*containers: client.V1Container) -> client.V1Deployment:
    return client.V1Deployment(
        metadata=client.V1ObjectMeta(name="controller-manager", namespace="system"),
        spec=client.V1DeploymentSpec(
            selector=client.V1LabelSelector(match_labels={"control-plane": "trustyai"}),
            template=client.V1PodTemplateSpec(spec=client.V1PodSpec(containers=list(containers))),
        ),
    )


def _http(port: int | str) -> client.V1Probe:
    return client.V1Probe(http_get=client.V1HTTPGetAction(path="/healthz", port=port))


def _manager(ports: list[dict] | None = None, **probes: client.V1Probe) -> client.V1Container:
    return client.V1Container(
        name="manager",
        image="manager:test",
        ports=None if ports is None else [client.V1ContainerPort(**port) for port in ports],
        **probes,
    )


def test_the_probe_names_come_from_the_client_model() -> None:
    """The list is the model's own, so a name cannot be misspelt out of the check."""
    from_the_model = {name for name, field in client.V1Container.attribute_map.items() if field.endswith("Probe")}

    assert set(PORT_PROBES) == from_the_model
    assert set(PORT_PROBES) == {"liveness_probe", "readiness_probe", "startup_probe"}


def test_a_declared_port_is_read_by_number_and_by_name() -> None:
    """Both spellings a probe may use resolve to the same declaration."""
    container = _manager(ports=HEALTH, liveness_probe=_http(8081), readiness_probe=_http("health"))

    assert probe_port_targets(container) == {"liveness_probe": 8081, "readiness_probe": "health"}
    assert_probe_ports_declared(_deployment(container))


def test_an_undeclared_number_fails() -> None:
    with pytest.raises(AssertionError, match="probes liveness_probe on port 8081"):
        assert_probe_ports_declared(_deployment(_manager(ports=METRICS, liveness_probe=_http(8081))))


def test_an_undeclared_name_fails() -> None:
    with pytest.raises(AssertionError, match="probes readiness_probe on port 'webhook-server'"):
        assert_probe_ports_declared(_deployment(_manager(ports=HEALTH, readiness_probe=_http("webhook-server"))))


def test_a_sidecar_declaration_is_not_the_managers() -> None:
    """Each container is compared with its own ports, not with the pod's."""
    sidecar = client.V1Container(
        name="kube-rbac-proxy",
        image="proxy:test",
        ports=[client.V1ContainerPort(container_port=8443, name="proxy", protocol="TCP")],
        liveness_probe=client.V1Probe(tcp_socket=client.V1TCPSocketAction(port=8443)),
    )

    assert_probe_ports_declared(_deployment(_manager(ports=HEALTH, liveness_probe=_http(8081)), sidecar))
    with pytest.raises(AssertionError, match="container 'manager'"):
        assert_probe_ports_declared(_deployment(_manager(liveness_probe=_http(8081)), sidecar))


def test_an_exec_probe_and_an_absent_probe_carry_no_target() -> None:
    """A command probe connects to nothing, so it is neither checked nor counted."""
    container = _manager(readiness_probe=client.V1Probe(_exec=client.V1ExecAction(command=["true"])))

    assert probe_port_targets(container) == {}
    assert probe_port_targets(_manager()) == {}
    assert_probe_ports_declared(_deployment(container))


def test_a_startup_probe_and_a_grpc_target_are_checked() -> None:
    """The check reads every probe and every handler, not only HTTP on liveness."""
    with pytest.raises(AssertionError, match="probes startup_probe on port 8082"):
        assert_probe_ports_declared(_deployment(_manager(ports=HEALTH, startup_probe=_http(8082))))

    grpc = client.V1Probe(grpc=client.V1GRPCAction(port=9090))
    with pytest.raises(AssertionError, match="probes liveness_probe on port 9090"):
        assert_probe_ports_declared(_deployment(_manager(ports=HEALTH, liveness_probe=grpc)))
    assert probe_port_targets(_manager(ports=[{"container_port": 9090, "name": "rpc"}], liveness_probe=grpc)) == {
        "liveness_probe": 9090
    }
