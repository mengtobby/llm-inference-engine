"""Offline model-test discovery and shared model fixtures."""

import pytest
from hf_oracle import load_hf_reference

from minivllm.config import load_config
from minivllm.hub import load_stop_ids, resolve_model_dir
from minivllm.tokenizer import load_tokenizer
from minivllm.weights import load_weights


def pytest_configure(config):
    config.addinivalue_line("markers", "model: requires a locally available real model checkpoint")


def pytest_collection_modifyitems(items):
    if not any(item.get_closest_marker("model") for item in items):
        return
    try:
        resolve_model_dir(local_only=True)
    except Exception as exc:
        skip = pytest.mark.skip(reason=f"real model checkpoint unavailable locally: {exc}")
        for item in items:
            if item.get_closest_marker("model"):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def model_dir():
    return resolve_model_dir(local_only=True)


@pytest.fixture(scope="session")
def qwen_config(model_dir):
    return load_config(model_dir)


@pytest.fixture(scope="session")
def qwen_weights(model_dir, qwen_config):
    return load_weights(model_dir, qwen_config)


@pytest.fixture(scope="session")
def hf_qwen(model_dir):
    return load_hf_reference(model_dir)


@pytest.fixture(scope="session")
def tokenizer(model_dir):
    return load_tokenizer(model_dir)


@pytest.fixture(scope="session")
def stop_ids(model_dir):
    return load_stop_ids(model_dir)
