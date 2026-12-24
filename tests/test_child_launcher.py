"""Regression tests for the non-elevating authenticated child launcher.

All helpers run with the test process's existing permissions. No privilege
transition, network connection, or credential prompt is attempted.
"""

from __future__ import annotations

import os
import socket
import sys
import time

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    ChildLaunchError,
    _stop_process_group,
    launch_child,
)
from envsight.privileged_session import SessionMessage, SessionState


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"),
    reason="The launcher authenticates Linux Unix-domain socket peers.",
)


CONNECT_HELPER = """
import socket
import sys
import time
assert sys.argv[-2] == '--envsight-session-socket'
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(sys.argv[-1])
time.sleep(10)
"""

EXIT_HELPER = "import sys; sys.exit(0)"
SLEEP_HELPER = "import time; time.sleep(10)"


def config_for(script: str, *, startup: float = 5.0, messages: int = 8) -> ChildLaunchConfig:
    return ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-c", script),
        startup_timeout_seconds=startup,
        session_timeout_seconds=0.5,
        max_messages=messages,
    )


@pytest.mark.parametrize("path", ["python", "relative/python", "", "/tmp/../bin/python", "/bin/python\x00evil"])
def test_rejects_unsafe_executable_paths(path: str) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable=path)


@pytest.mark.parametrize("arguments", [["-c"], ("ok", "bad\x00argument"), (42,)])
def test_rejects_invalid_arguments(arguments: object) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable="/usr/bin/python3", arguments=arguments)


@pytest.mark.parametrize("field,value", [
    ("startup_timeout_seconds", 0),
    ("startup_timeout_seconds", 31),
    ("startup_timeout_seconds", True),
    ("session_timeout_seconds", 0),
    ("session_timeout_seconds", 31),
    ("max_messages", 0),
    ("max_messages", 129),
    ("max_messages", True),
])
def test_rejects_invalid_resource_limits(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable="/usr/bin/python3", **{field: value})


def test_rejects_non_config_input() -> None:
    with pytest.raises(TypeError):
        launch_child("/usr/bin/python3")  # type: ignore[arg-type]


def test_authenticates_actual_child_pid_and_existing_uid() -> None:
    with launch_child(config_for(CONNECT_HELPER)) as child:
        assert child.pid > 0
        assert not child.closed
        assert child.session.state == SessionState.PEER_VERIFIED
        peer = child.session.peer_identity
        assert peer is not None
        assert peer.pid == child.pid
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()
        assert peer.verification_method == "linux_so_peercred"
    assert child.closed
    assert child.session.state == SessionState.CLOSED
    assert child._process.poll() is not None
    assert not os.path.exists(child._directory)


def test_close_is_idempotent_and_context_reentry_is_rejected() -> None:
    child = launch_child(config_for(CONNECT_HELPER))
    child.close()
    child.close()
    assert child.closed
    with pytest.raises(ChildLaunchError):
        child.__enter__()


def test_child_exit_before_connect_fails_closed() -> None:
    with pytest.raises(ChildLaunchError):
        launch_child(config_for(EXIT_HELPER))


def test_child_that_never_connects_times_out() -> None:
    start = time.monotonic()
    with pytest.raises(ChildLaunchError):
        launch_child(config_for(SLEEP_HELPER, startup=0.15))
    assert time.monotonic() - start < 4


def test_missing_executable_fails_closed() -> None:
    with pytest.raises(ChildLaunchError):
        launch_child(ChildLaunchConfig(executable="/definitely/not/an/envsight/helper"))


def test_authenticated_child_does_not_gain_privileges() -> None:
    with launch_child(config_for(CONNECT_HELPER)) as child:
        peer = child.session.peer_identity
        assert peer is not None
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()
        # SO_PEERCRED intentionally does not attest the effective UID.
        assert not hasattr(peer, "euid")


def test_message_budget_is_propagated_to_session() -> None:
    with launch_child(config_for(CONNECT_HELPER, messages=1)) as child:
        child.session.send(SessionMessage(kind="hello", request_id="one", payload={}))
        assert child.session.messages_exchanged == 1
        with pytest.raises(Exception):
            child.session.send(SessionMessage(kind="hello", request_id="two", payload={}))
        assert child.session.state == SessionState.CLOSED


def test_process_group_stop_is_idempotent_for_exited_process() -> None:
    import subprocess
    proc = subprocess.Popen(
        [sys.executable, "-c", EXIT_HELPER],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    proc.wait(timeout=3)
    _stop_process_group(proc)
    assert proc.poll() is not None
