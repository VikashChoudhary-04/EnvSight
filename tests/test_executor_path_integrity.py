"""Regression tests for conservative executable pathname preflight.

These tests use synthetic lstat metadata, so they do not require root access
or depend on the GitHub runner's filesystem layout. They do not claim to
establish race-free execution or executable-content authenticity.
"""
from __future__ import annotations

import errno
import os
import stat
from types import SimpleNamespace

import pytest

from envsight import executor


def _metadata(mode: int, uid: int = 0) -> SimpleNamespace:
    return SimpleNamespace(st_mode=mode, st_uid=uid)


def _install_filesystem(monkeypatch: pytest.MonkeyPatch, entries: dict[str, object]) -> list[str]:
    inspected: list[str] = []

    def fake_lstat(path: str) -> object:
        inspected.append(path)
        entry = entries.get(path)
        if entry is None:
            raise FileNotFoundError(errno.ENOENT, "missing", path)
        if isinstance(entry, BaseException):
            raise entry
        return entry

    monkeypatch.setattr(executor.os, "lstat", fake_lstat)
    return inspected


def _trusted_tree() -> dict[str, object]:
    return {
        "/usr": _metadata(stat.S_IFDIR | 0o755),
        "/usr/bin": _metadata(stat.S_IFDIR | 0o755),
        "/usr/bin/uname": _metadata(stat.S_IFREG | 0o755),
    }


def test_root_owned_nonwritable_regular_executable_is_accepted(monkeypatch):
    inspected = _install_filesystem(monkeypatch, _trusted_tree())
    assert executor._trusted_executable_path("/usr/bin/uname") is True
    assert inspected == ["/usr", "/usr/bin", "/usr/bin/uname"]


@pytest.mark.parametrize("path", [
    "", "uname", "usr/bin/uname", "/", "/usr/", "/usr//bin/uname",
    "/usr/./bin/uname", "/usr/../bin/uname", "/./usr/bin/uname",
    "/usr/bin/../../bin/uname", None, 123,
])
def test_malformed_paths_fail_before_filesystem_access(monkeypatch, path):
    inspected = _install_filesystem(monkeypatch, _trusted_tree())
    assert executor._trusted_executable_path(path) is False
    assert inspected == []


@pytest.mark.parametrize("component", ["/usr", "/usr/bin", "/usr/bin/uname"])
def test_symlinks_at_any_component_are_rejected(monkeypatch, component):
    entries = _trusted_tree()
    entries[component] = _metadata(stat.S_IFLNK | 0o777)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


@pytest.mark.parametrize("component", ["/usr", "/usr/bin", "/usr/bin/uname"])
def test_nonroot_owner_at_any_component_is_rejected(monkeypatch, component):
    entries = _trusted_tree()
    original = entries[component]
    entries[component] = _metadata(original.st_mode, uid=1000)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


@pytest.mark.parametrize("component", ["/usr", "/usr/bin", "/usr/bin/uname"])
@pytest.mark.parametrize("write_bit", [stat.S_IWGRP, stat.S_IWOTH])
def test_group_or_other_writable_component_is_rejected(monkeypatch, component, write_bit):
    entries = _trusted_tree()
    original = entries[component]
    entries[component] = _metadata(original.st_mode | write_bit)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


@pytest.mark.parametrize("mode", [
    stat.S_IFDIR | 0o755,
    stat.S_IFIFO | 0o755,
    stat.S_IFSOCK | 0o755,
    stat.S_IFCHR | 0o755,
    stat.S_IFREG | 0o644,
    stat.S_IFREG | 0o600,
])
def test_final_component_must_be_executable_regular_file(monkeypatch, mode):
    entries = _trusted_tree()
    entries["/usr/bin/uname"] = _metadata(mode)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


@pytest.mark.parametrize("mode", [
    stat.S_IFREG | 0o755,
    stat.S_IFIFO | 0o755,
    stat.S_IFLNK | 0o777,
])
def test_intermediate_components_must_be_directories(monkeypatch, mode):
    entries = _trusted_tree()
    entries["/usr/bin"] = _metadata(mode)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


@pytest.mark.parametrize("error", [
    FileNotFoundError(errno.ENOENT, "missing"),
    PermissionError(errno.EACCES, "denied"),
    OSError(errno.EIO, "I/O error"),
])
def test_filesystem_errors_fail_closed(monkeypatch, error):
    entries = _trusted_tree()
    entries["/usr/bin"] = error
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


def test_missing_final_executable_fails_closed(monkeypatch):
    entries = _trusted_tree()
    del entries["/usr/bin/uname"]
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is False


def test_owner_only_writable_executable_is_permitted(monkeypatch):
    entries = _trusted_tree()
    entries["/usr/bin/uname"] = _metadata(stat.S_IFREG | 0o700)
    _install_filesystem(monkeypatch, entries)
    assert executor._trusted_executable_path("/usr/bin/uname") is True


def test_path_is_inspected_from_root_component_by_component(monkeypatch):
    inspected = _install_filesystem(monkeypatch, {
        "/bin": _metadata(stat.S_IFDIR | 0o755),
        "/bin/tool": _metadata(stat.S_IFREG | 0o555),
    })
    assert executor._trusted_executable_path("/bin/tool") is True
    assert inspected == ["/bin", "/bin/tool"]
