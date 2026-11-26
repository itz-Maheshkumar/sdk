# Copyright 2026 The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for core Docker adapter operations without a Docker daemon."""

from unittest.mock import MagicMock

import pytest

from kubeflow.trainer.backends.container.adapters.docker import DockerClientAdapter


@pytest.fixture
def adapter() -> DockerClientAdapter:
    """Construct an adapter with a mocked client, avoiding optional Docker imports."""
    instance = DockerClientAdapter.__new__(DockerClientAdapter)
    instance.client = MagicMock()
    return instance


def test_ping(adapter: DockerClientAdapter) -> None:
    adapter.ping()
    adapter.client.ping.assert_called_once_with()


def test_create_network_when_existing(adapter: DockerClientAdapter) -> None:
    assert adapter.create_network("training", {"team": "ml"}) == "training"
    adapter.client.networks.get.assert_called_once_with("training")
    adapter.client.networks.create.assert_not_called()


def test_create_network_when_missing(adapter: DockerClientAdapter) -> None:
    adapter.client.networks.get.side_effect = Exception("not found")
    assert adapter.create_network("training", {"team": "ml"}) == "training"
    adapter.client.networks.create.assert_called_once_with(
        name="training", check_duplicate=True, labels={"team": "ml"}
    )


def test_delete_network(adapter: DockerClientAdapter) -> None:
    adapter.delete_network("training")
    adapter.client.networks.get.return_value.remove.assert_called_once_with()


def test_delete_missing_network_is_ignored(adapter: DockerClientAdapter) -> None:
    adapter.client.networks.get.side_effect = Exception("not found")
    adapter.delete_network("missing")  # should not raise


def test_create_and_start_container(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.run.return_value.id = "container-123"
    result = adapter.create_and_start_container(
        image="python:3.12",
        command=["python", "train.py"],
        name="training",
        network_id="training-net",
        environment={"MODE": "test"},
        labels={"app": "trainer"},
        volumes={},
        working_dir="/workspace",
    )
    assert result == "container-123"
    adapter.client.containers.run.assert_called_once_with(
        image="python:3.12",
        command=("python", "train.py"),
        name="training",
        detach=True,
        working_dir="/workspace",
        network="training-net",
        environment={"MODE": "test"},
        labels={"app": "trainer"},
        volumes={},
        auto_remove=False,
    )


def test_get_container(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.return_value = "a-container"
    assert adapter.get_container("container-123") == "a-container"
    adapter.client.containers.get.assert_called_once_with("container-123")


def test_container_logs_not_following(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.logs.return_value = b"line1\nline2\n"
    assert list(adapter.container_logs("container-123", follow=False)) == ["line1\nline2\n"]
    container.logs.assert_called_once_with(stream=False, follow=False)


def test_container_logs_following(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.logs.return_value = [b"chunk1", b"chunk2"]
    assert list(adapter.container_logs("container-123", follow=True)) == ["chunk1", "chunk2"]
    container.logs.assert_called_once_with(stream=True, follow=True)


def test_stop_container(adapter: DockerClientAdapter) -> None:
    adapter.stop_container("container-123", timeout=5)
    adapter.client.containers.get.return_value.stop.assert_called_once_with(timeout=5)


def test_remove_container(adapter: DockerClientAdapter) -> None:
    adapter.remove_container("container-123", force=True)
    adapter.client.containers.get.return_value.remove.assert_called_once_with(force=True)


def test_pull_image(adapter: DockerClientAdapter) -> None:
    adapter.pull_image("python:3.12")
    adapter.client.images.pull.assert_called_once_with("python:3.12")


def test_image_exists(adapter: DockerClientAdapter) -> None:
    assert adapter.image_exists("python:3.12") is True
    adapter.client.images.get.side_effect = Exception("not found")
    assert adapter.image_exists("missing") is False


def test_run_oneoff_container(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.run.return_value = b"output bytes"
    result = adapter.run_oneoff_container("python:3.12", ["python", "-c", "print(1)"])
    assert result == "output bytes"
    adapter.client.containers.run.assert_called_once_with(
        image="python:3.12", command=("python", "-c", "print(1)"), detach=False, remove=True
    )


def test_run_oneoff_container_failure(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.run.side_effect = Exception("boom")
    with pytest.raises(RuntimeError, match="One-off container failed to run"):
        adapter.run_oneoff_container("python:3.12", ["python"])


def test_container_status_with_exit_code(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.status = "exited"
    container.attrs = {"State": {"ExitCode": 1}}
    assert adapter.container_status("container-123") == ("exited", 1)


def test_container_status_running_has_no_exit_code(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.status = "running"
    assert adapter.container_status("container-123") == ("running", None)


def test_container_status_missing(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.side_effect = Exception("not found")
    assert adapter.container_status("missing") == ("unknown", None)


def test_get_container_ip_exact_network(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.attrs = {"NetworkSettings": {"Networks": {"training": {"IPAddress": "10.0.0.2"}}}}
    assert adapter.get_container_ip("container-123", "training") == "10.0.0.2"
    container.reload.assert_called_once_with()


def test_get_container_ip_falls_back_to_first_available(adapter: DockerClientAdapter) -> None:
    container = adapter.client.containers.get.return_value
    container.attrs = {"NetworkSettings": {"Networks": {"other": {"IPAddress": "10.0.0.5"}}}}
    assert adapter.get_container_ip("container-123", "training") == "10.0.0.5"


def test_get_container_ip_missing_container(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.side_effect = Exception("not found")
    assert adapter.get_container_ip("missing", "training") is None


def test_list_containers(adapter: DockerClientAdapter) -> None:
    container = MagicMock()
    container.id = "container-123"
    container.name = "training"
    container.labels = {"app": "trainer"}
    container.status = "running"
    container.attrs = {"Created": "2026-01-01T00:00:00Z"}
    adapter.client.containers.list.return_value = [container]

    result = adapter.list_containers(filters={"label": ["app=trainer"]})

    assert result == [
        {
            "id": "container-123",
            "name": "training",
            "labels": {"app": "trainer"},
            "status": "running",
            "created": "2026-01-01T00:00:00Z",
        }
    ]
    adapter.client.containers.list.assert_called_once_with(
        all=True, filters={"label": ["app=trainer"]}
    )


def test_list_containers_on_error_returns_empty_list(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.list.side_effect = Exception("boom")
    assert adapter.list_containers() == []


def test_get_network(adapter: DockerClientAdapter) -> None:
    network = adapter.client.networks.get.return_value
    network.id = "net-123"
    network.name = "training"
    network.attrs = {"Labels": {"team": "ml"}}
    assert adapter.get_network("training") == {
        "id": "net-123",
        "name": "training",
        "labels": {"team": "ml"},
    }


def test_get_network_missing(adapter: DockerClientAdapter) -> None:
    adapter.client.networks.get.side_effect = Exception("not found")
    assert adapter.get_network("missing") is None


def test_wait_for_container_dict_result(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.return_value.wait.return_value = {"StatusCode": 0}
    assert adapter.wait_for_container("container-123", timeout=15) == 0
    adapter.client.containers.get.return_value.wait.assert_called_once_with(timeout=15)


def test_wait_for_container_int_result(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.return_value.wait.return_value = "1"
    assert adapter.wait_for_container("container-123", timeout=15) == 1


def test_wait_for_container_timeout(adapter: DockerClientAdapter) -> None:
    adapter.client.containers.get.return_value.wait.side_effect = Exception("timeout reached")
    with pytest.raises(TimeoutError, match="did not exit within 15 seconds"):
        adapter.wait_for_container("container-123", timeout=15)
