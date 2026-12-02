import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tilelang.ascend.torch_exchange import npu_current_raw_stream


@pytest.fixture
def torch_npu_runtime(monkeypatch):
    runtime = SimpleNamespace(
        current_device=Mock(return_value=2),
        current_stream=Mock(return_value=SimpleNamespace(npu_stream=4242)),
    )
    monkeypatch.setattr(torch, "npu", runtime, raising=False)
    return runtime


def test_npu_current_raw_stream_uses_native_accessor(monkeypatch, torch_npu_runtime):
    get_raw_stream = Mock(return_value=99)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=SimpleNamespace(_npu_getCurrentRawStream=get_raw_stream)))

    assert npu_current_raw_stream() == 99
    get_raw_stream.assert_called_once_with(2)
    torch_npu_runtime.current_stream.assert_not_called()


@pytest.mark.parametrize(
    "extension",
    [None, SimpleNamespace(), SimpleNamespace(_C=SimpleNamespace())],
    ids=["missing-torch-npu", "missing-native-extension", "missing-native-accessor"],
)
def test_npu_current_raw_stream_falls_back_without_native_accessor(monkeypatch, torch_npu_runtime, extension):
    monkeypatch.setitem(sys.modules, "torch_npu", extension)

    assert npu_current_raw_stream() == 4242
    torch_npu_runtime.current_stream.assert_called_once_with()


def test_npu_current_raw_stream_propagates_accessor_error(monkeypatch, torch_npu_runtime):
    get_raw_stream = Mock(side_effect=AttributeError("native stream accessor failed"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=SimpleNamespace(_npu_getCurrentRawStream=get_raw_stream)))

    with pytest.raises(AttributeError, match="native stream accessor failed"):
        npu_current_raw_stream()

    get_raw_stream.assert_called_once_with(2)
    torch_npu_runtime.current_stream.assert_not_called()
