"""The launcher's pod request and the pod RunPod returns are translated to and from the v2 API. Makes no RunPod call."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.log_probability_persona_check import launch_and_stop_runpod_scoring_pod as launcher  # noqa: E402
from scripts.shared import pod_self_deletion_shell_commands_for_runpod_pods as self_deletion  # noqa: E402

REQUEST = {"name": "n", "imageName": "i", "cloudType": "SECURE", "computeType": "GPU", "gpuCount": 1, "gpuTypeIds": ["NVIDIA H200"],
           "gpuTypePriority": "custom", "containerDiskInGb": 50, "volumeInGb": 100, "volumeMountPath": "/workspace",
           "ports": ["22/tcp"], "supportPublicIp": True, "interruptible": False, "env": {"PUBLIC_KEY": "k"}}


def test_creation_body_keeps_gpu_disk_volume_ports_and_key():
    assert launcher.version_2_creation_body(REQUEST) == {
        "name": "n", "image": "i", "cloud": "SECURE", "gpu": {"id": "NVIDIA H200", "count": 1}, "disk": 50,
        "mounts": {"persistent": {"size": 100, "path": "/workspace"}}, "ports": ["22/tcp"], "env": {"PUBLIC_KEY": "k"}}


def test_several_gpu_types_are_refused():
    with pytest.raises(ValueError):
        launcher.version_2_creation_body({**REQUEST, "gpuTypeIds": ["a", "b"]})


def test_price_and_ssh_address_reach_the_launcher():
    pod = launcher.pod_with_launcher_field_names({"id": "p", "cost": 5.29, "ssh": {"proxy": None, "direct": {"host": "1.2.3.4", "port": 10022}}})
    assert launcher.pod_cost_per_hour(pod) == 5.29 and pod["publicIp"] == "1.2.3.4" and pod["portMappings"] == {"22": 10022}


def test_pod_without_an_ssh_address_yet_is_not_ready_and_a_missing_price_is_an_error():
    pod = launcher.pod_with_launcher_field_names({"id": "p", "ssh": {"proxy": None, "direct": None}})
    assert pod["publicIp"] is None and pod["portMappings"] == {}
    with pytest.raises(RuntimeError):
        launcher.pod_cost_per_hour(pod)


def test_watchdog_deletes_through_the_same_api_version():
    assert launcher.RUNPOD_REST_BASE_URL == "https://api.runpod.io/v2"
    assert "https://api.runpod.io/v2/pods/" in self_deletion.build_delete_this_pod_shell_command()
    assert "https://api.runpod.io/v2/pods/" in launcher.build_self_termination_watchdog_command(60)
