"""KernelExplainer dataframe input parity, based on tests/explainers/test_kernel.py."""

from io import BytesIO

import numpy as np
import pandas as pd
import polars as pl
import pytest

import shap
from parity_test import _utils
from shap.utils._exceptions import DimensionError


def test_kernel_explainer_dataframe_inputs_match():
    pandas_frame, polars_frame, _ = _utils.make_numeric_pandas_polars_frames(n_rows=12)
    coefficients = np.array([1.0, -0.5, 0.25])

    def model(x):
        return np.asarray(x) @ coefficients

    explanations = []
    shap_values = []

    for frame in (pandas_frame, polars_frame):
        explainer = shap.KernelExplainer(model, frame, seed=0)
        explanations.append(explainer(frame[:2]))
        shap_values.append(explainer.shap_values(frame[:2], nsamples=20))

    _utils.assert_explanations_equal(*explanations)
    np.testing.assert_array_equal(shap_values[0], shap_values[1])


@pytest.mark.parametrize("background_type", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"])
@pytest.mark.parametrize("input_type", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"])
def test_kernel_reordered_columns(background_type, input_type):
    background = background_type({"a": [0.0], "b": [0.0], "c": [0.0]})
    rows = input_type({"c": [3.0, -2.0], "a": [1.0, 0.0], "b": [2.0, 0.0]})
    coefficients = np.array([1.0, -2.0, 4.0])

    def model(x):
        prediction = x @ coefficients
        return pd.DataFrame({"prediction": prediction, "negative": -prediction})

    explainer = shap.KernelExplainer(model, background)
    explanation = explainer(rows)

    assert explanation.feature_names == ["c", "a", "b"]
    np.testing.assert_array_equal(explanation.data, [[3.0, 1.0, 2.0], [-2.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        explanation.values,
        [[[12.0, -12.0], [1.0, -1.0], [-4.0, 4.0]], [[-8.0, 8.0], [0.0, 0.0], [0.0, 0.0]]],
    )
    np.testing.assert_allclose(explainer.explain(rows[:1]), explanation.values[0])
    np.testing.assert_array_equal(explainer.varying_groups(rows[1:]), [2])


@pytest.mark.parametrize("series_type", [pd.Series, pl.Series], ids=["pandas", "polars"])
def test_kernel_series_as_single_sample(series_type):
    background = series_type([1.0, 2.0])
    row = series_type([3.0, 5.0])
    explainer = shap.KernelExplainer(lambda x: x.sum(axis=1), background)
    np.testing.assert_allclose(explainer.shap_values(row), [2.0, 3.0])
    np.testing.assert_allclose(explainer.explain(row), [2.0, 3.0])
    np.testing.assert_array_equal(explainer.varying_groups(series_type([1.0, 5.0])), [1])


@pytest.mark.parametrize("input_type", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"])
def test_kernel_addsample_with_reordered_columns(input_type):
    observed = []

    def model(x):
        observed.append(np.asarray(x).copy())
        return x.sum(axis=1)

    background = input_type({"a": [0.0], "b": [0.0], "c": [0.0]})
    explainer = shap.KernelExplainer(model, background)
    explainer.explain(np.array([[1.0, 2.0, 3.0]]))
    explainer.allocate()
    row = input_type({"c": [3.0], "a": [1.0], "b": [2.0]})
    explainer.addsample(x=row, m=np.array([1.0, 0.0, 1.0]), w=1.0)
    explainer.run()
    np.testing.assert_array_equal(observed[-1], [[1.0, 0.0, 3.0]])


def test_kernel_polars_mismatched_columns():
    background = pl.DataFrame({"a": [0.0], "b": [0.0]})
    explainer = shap.KernelExplainer(lambda x: x.sum(axis=1), background)
    with pytest.raises(ValueError, match=r"missing=\['b'\], unexpected=\['c'\]"):
        explainer.shap_values(pl.DataFrame({"a": [1.0], "c": [2.0]}))


def test_kernel_varying_groups_requires_one_row():
    rows = pl.DataFrame({"a": [0.0, 1.0]})
    explainer = shap.KernelExplainer(lambda x: x.sum(axis=1), rows[:1])
    with pytest.raises(DimensionError, match="exactly one row"):
        explainer.varying_groups(rows)


def test_kernel_polars_background_columns_survive_serialization():
    background = pl.DataFrame({"a": [0.0], "b": [0.0]})
    rows = pl.DataFrame({"b": [3.0], "a": [1.0]})
    explainer = shap.KernelExplainer(lambda x: x[:, 0] + 2 * x[:, 1], background)
    with BytesIO() as stream:
        explainer.save(stream)
        stream.seek(0)
        restored = shap.KernelExplainer.load(stream)
    np.testing.assert_allclose(restored(rows).values, [[6.0, 1.0]])


def test_kernel_keep_index_requires_indexed_frame():
    data = {"a": [1.0], "b": [2.0]}

    def model(x):
        return x.sum(axis=1)

    with pytest.raises(ValueError, match="keep_index"):
        shap.KernelExplainer(model, pl.DataFrame(data), keep_index=True)
    explainer = shap.KernelExplainer(model, pd.DataFrame(data), keep_index=True)
    with pytest.raises(ValueError, match="keep_index"):
        explainer(pl.DataFrame(data))
