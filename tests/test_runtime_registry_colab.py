"""Tests for Colab CUDA wheel-tag selection and runtime_registry version matching."""
from __future__ import annotations

from colab.colab_setup import select_cuda_tag
from mocap.runtime_registry import _version_matches


def test_select_cuda_tag():
    assert select_cuda_tag('575.51.03') == 'cu128'
    assert select_cuda_tag('570.86.10') == 'cu128'
    assert select_cuda_tag('560.35.03') == 'cu126'
    assert select_cuda_tag('550.54.15') == 'cu126'
    assert select_cuda_tag('535.104.05') == 'cu126'


def test_runtime_registry_colab_torch_version_matching():
    assert _version_matches('2.7.1+cu128', '2.7.1+cu128', colab_mode=False) is True
    assert _version_matches('2.7.1+cu126', '2.7.1+cu128', colab_mode=False) is False
    assert _version_matches('2.7.1+cu126', '2.7.1+cu128', colab_mode=True) is True
    assert _version_matches('2.7.1+cu124', '2.7.1+cu128', colab_mode=True) is True
    assert _version_matches('2.8.0+cu126', '2.8.0+cu128', colab_mode=True) is True
    # Different major/minor must still be rejected.
    assert _version_matches('2.6.0+cu126', '2.7.1+cu128', colab_mode=True) is False
    assert _version_matches('1.15.3', '1.15.3', colab_mode=True) is True
    assert _version_matches('1.15.2', '1.15.3', colab_mode=True) is False
