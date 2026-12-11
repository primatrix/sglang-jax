from types import SimpleNamespace

import pytest

from sgl_jax.srt.speculative.standalone_devices import (
    draft_device_environment,
    isolate_draft_devices,
    isolate_target_devices,
)


@pytest.fixture(autouse=True)
def restore_process_environment(monkeypatch):
    for name in ("TPU_VISIBLE_CHIPS", "TPU_PROCESS_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS"):
        monkeypatch.delenv(name, raising=False)


def args(target, draft, mode="ssd"):
    return SimpleNamespace(
        device="tpu",
        device_indexes=target,
        speculative_draft_device_indexes=draft,
        speculative_standalone_mode=mode,
        uses_standalone_draft=lambda: True,
    )


def test_ironwood_partitions_filter_chips_and_remap_cores(monkeypatch):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    target_args = args([0, 1, 2, 3], [4, 5, 6, 7])
    assert draft_device_environment(target_args)["TPU_VISIBLE_CHIPS"] == "2,3"
    isolate_target_devices(target_args)
    assert target_args.device_indexes == [0, 1, 2, 3]
    draft_args = isolate_draft_devices(target_args)
    assert draft_args.speculative_draft_device_indexes == [0, 1, 2, 3]
    assert target_args.speculative_draft_device_indexes == [4, 5, 6, 7]


def test_ironwood_odd_core_preserves_local_core_index(monkeypatch):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    draft_args = isolate_draft_devices(args([0, 1], [7]))
    assert draft_args.speculative_draft_device_indexes == [1]


def test_disjoint_cores_cannot_share_a_chip_across_processes(monkeypatch):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    with pytest.raises(ValueError, match="disjoint physical TPU chips"):
        isolate_target_devices(args([0], [1]))


def test_serial_ironwood_tp8_uses_four_chips(monkeypatch):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "tpu7x-8")
    target_args = args(list(range(8)), list(range(8)), mode="serial")
    assert draft_device_environment(target_args)["TPU_VISIBLE_CHIPS"] == "0,1,2,3"
    isolate_target_devices(target_args)
    assert target_args.device_indexes == list(range(8))
    assert target_args.speculative_draft_device_indexes == list(range(8))


def test_single_core_chip_visibility_is_unchanged(monkeypatch):
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-4")
    target_args = args([0, 1], [2, 3])
    assert draft_device_environment(target_args)["TPU_VISIBLE_CHIPS"] == "2,3"
    assert isolate_draft_devices(target_args).speculative_draft_device_indexes == [0, 1]
