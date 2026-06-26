from __future__ import annotations

import contextlib
from importlib.metadata import entry_points as get_entry_points
from typing import TYPE_CHECKING

import numpy as np

from zarr.errors import DataTypeValidationError

if TYPE_CHECKING:
    from zarr.core.common import ZarrFormat
    from zarr.core.dtype.common import DTypeJSON
    from zarr.core.dtype.wrapper import TBaseDType, TBaseScalar, ZDType

# The data type registry is just a mapping from a canonical name to a ZDType class.
# Resolution logic (matching a native dtype or a JSON document to a registered type) lives in the
# free functions below rather than on the mapping itself, so the registry stays a plain dict that
# anyone can read, copy, or populate.
DataTypeRegistry = dict[str, "type[ZDType[TBaseDType, TBaseScalar]]"]

# The global registry. Built-in data types are registered into this at import time (see
# ``zarr.core.dtype.__init__``), and third parties can add to it via ``register_data_type``.
data_type_registry: DataTypeRegistry = {}


def register_data_type(
    cls: type[ZDType[TBaseDType, TBaseScalar]],
    *,
    name: str | None = None,
    registry: DataTypeRegistry | None = None,
) -> None:
    """
    Register a ZDType class under its canonical name.

    Parameters
    ----------
    cls : type[ZDType]
        The data type class to register.
    name : str, optional
        The name to register the class under. Defaults to ``cls._zarr_v3_name``.
    registry : dict, optional
        The registry to register into. Defaults to the global registry.
    """
    if registry is None:
        registry = data_type_registry
    registry[name if name is not None else cls._zarr_v3_name] = cls


def unregister_data_type(name: str, *, registry: DataTypeRegistry | None = None) -> None:
    """
    Remove a data type from the registry by its canonical name.

    Raises
    ------
    KeyError
        If the data type is not found in the registry.
    """
    if registry is None:
        registry = data_type_registry
    del registry[name]


def load_data_type_entrypoints(*, registry: DataTypeRegistry | None = None) -> None:
    """
    Discover and register data types advertised via the ``zarr.data_type`` entry point group.
    """
    entry_points = get_entry_points()
    for e in (
        *entry_points.select(group="zarr.data_type"),
        *entry_points.select(group="zarr", name="data_type"),
    ):
        register_data_type(e.load(), registry=registry)


def match_dtype(
    dtype: TBaseDType, *, registry: DataTypeRegistry | None = None
) -> ZDType[TBaseDType, TBaseScalar]:
    """
    Match a native data type, e.g. a NumPy data type, to a registered ZDType.

    Parameters
    ----------
    dtype : TBaseDType
        The native data type to match.

    Returns
    -------
    ZDType[TBaseDType, TBaseScalar]
        The matched ZDType corresponding to the provided NumPy data type.

    Raises
    ------
    ValueError
        If the data type is a NumPy "Object" type, which is ambiguous, or if multiple
        or no Zarr data types are found that match the provided dtype.

    Notes
    -----
    This function attempts to resolve a Zarr data type from a given native data type.
    If the dtype is a NumPy "Object" data type, it raises a ValueError, as this type
    can represent multiple Zarr data types. In such cases, a specific Zarr data type
    should be explicitly constructed instead of relying on dynamic resolution.

    If multiple matches are found, it will also raise a ValueError. In this case
    conflicting data types must be unregistered, or the Zarr data type should be explicitly
    constructed.
    """
    if registry is None:
        registry = data_type_registry

    if dtype == np.dtype("O"):
        msg = (
            f"Zarr data type resolution from {dtype} failed. "
            'Attempted to resolve a zarr data type from a numpy "Object" data type, which is '
            'ambiguous, as multiple zarr data types can be represented by the numpy "Object" '
            "data type. "
            "In this case you should construct your array by providing a specific Zarr data "
            'type. For a list of Zarr data types that are compatible with the numpy "Object"'
            "data type, see https://github.com/zarr-developers/zarr-python/issues/3117"
        )
        raise ValueError(msg)
    matched: list[ZDType[TBaseDType, TBaseScalar]] = []
    for val in registry.values():
        # DataTypeValidationError means "this dtype doesn't match me", which is
        # expected and suppressed. Other exceptions (e.g. ValueError for a dtype
        # that matches the type but has an invalid configuration) are propagated
        # to the caller.
        with contextlib.suppress(DataTypeValidationError):
            matched.append(val.from_native_dtype(dtype))
    if len(matched) == 1:
        return matched[0]
    elif len(matched) > 1:
        msg = (
            f"Zarr data type resolution from {dtype} failed. "
            f"Multiple data type wrappers found that match dtype '{dtype}': {matched}. "
            "You should unregister one of these data types, or avoid Zarr data type inference "
            "entirely by providing a specific Zarr data type when creating your array."
            "For more information, see https://github.com/zarr-developers/zarr-python/issues/3117"
        )
        raise ValueError(msg)
    raise ValueError(f"No Zarr data type found that matches dtype '{dtype!r}'")


def match_json(
    data: DTypeJSON, *, zarr_format: ZarrFormat, registry: DataTypeRegistry | None = None
) -> ZDType[TBaseDType, TBaseScalar]:
    """
    Match a JSON representation of a data type to a registered ZDType.

    Parameters
    ----------
    data : DTypeJSON
        The JSON representation of a data type to match.
    zarr_format : ZarrFormat
        The Zarr format version to consider when matching data types.

    Returns
    -------
    ZDType[TBaseDType, TBaseScalar]
        The matched ZDType corresponding to the JSON representation.

    Raises
    ------
    ValueError
        If no matching Zarr data type is found for the given JSON data.
    """
    if registry is None:
        registry = data_type_registry

    for val in registry.values():
        try:
            return val.from_json(data, zarr_format=zarr_format)
        except DataTypeValidationError:
            pass
    raise ValueError(f"No Zarr data type found that matches {data!r}")
