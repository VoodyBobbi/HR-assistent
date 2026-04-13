"""Tests for the single-instance process lock."""

from __future__ import annotations

import os

import pytest

from utils.process_lock import ProcessAlreadyRunningError, build_instance_lock


@pytest.mark.skipif(os.name != "nt", reason="Windows mutex behavior is verified only on Windows")
def test_single_instance_lock_rejects_second_owner(tmp_path):
    first_lock = build_instance_lock(tmp_path)
    second_lock = build_instance_lock(tmp_path)

    try:
        first_lock.acquire()

        with pytest.raises(ProcessAlreadyRunningError):
            second_lock.acquire()
    finally:
        first_lock.release()
        second_lock.release()


@pytest.mark.skipif(os.name != "nt", reason="Windows mutex behavior is verified only on Windows")
def test_single_instance_lock_can_be_reacquired_after_release(tmp_path):
    first_lock = build_instance_lock(tmp_path)
    second_lock = build_instance_lock(tmp_path)

    try:
        first_lock.acquire()
    finally:
        first_lock.release()

    try:
        second_lock.acquire()
    finally:
        second_lock.release()
