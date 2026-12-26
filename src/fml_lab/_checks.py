"""Shared numerical input contracts. Time is an integer bar index."""

from operator import index

import numpy as np


def integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        value = index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer >= {minimum}") from error
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def real_array(values, ndim, name):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or values.ndim != ndim:
        raise ValueError(f"{name} must be a real {ndim}-D array")
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def indices(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if (
        values.dtype.kind == "u"
        and values.size
        and int(values.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{name} exceeds the bar index range")
    return values.astype(np.int64, copy=False)


def nonnegative(value, name):
    scalar = np.asarray(value)
    if scalar.ndim != 0 or scalar.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value
