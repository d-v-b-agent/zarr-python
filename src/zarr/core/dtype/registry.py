from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Mapping
from importlib.metadata import entry_points as get_entry_points
from typing import TYPE_CHECKING, cast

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

    # The NumPy "Object" dtype is a catch-all that can back many Zarr data types, so it cannot be
    # uniquely resolved from the native dtype alone.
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
    # Resolve via an index keyed on the NumPy dtype class rather than scanning every registered
    # data type. Each class maps to a single data type, except NumPy's VoidDType, which is shared
    # by the raw-bytes and structured data types (disambiguated by from_native_dtype via .fields).
    candidates = _native_dtype_index(registry).get(type(dtype), [])
    matched: list[ZDType[TBaseDType, TBaseScalar]] = []
    for cls in candidates:
        # DataTypeValidationError means "this dtype doesn't match me", which is expected and
        # suppressed. Other exceptions (e.g. ValueError for an unsupported configuration) propagate.
        with contextlib.suppress(DataTypeValidationError):
            matched.append(cls.from_native_dtype(dtype))
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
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

    Resolution normalizes the input to a data type *name* and looks that name up, rather than
    trying every registered data type in turn:

    - Zarr V3: the canonical name, an alias, or a parametric name (e.g. raw ``r<N>``) is mapped
      directly to its data type.
    - Zarr V2: object-codec-backed types are identified by their ``object_codec_id``; everything
      else is resolved through the native NumPy dtype (which also accepts wrong-but-parsable
      type strings such as ``">u1"`` unless the ``data_type_resolution`` config is ``"strict"``).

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
    if zarr_format == 2:
        return _match_json_v2(data, registry)
    if zarr_format == 3:
        return _match_json_v3(data, registry)
    raise ValueError(f"zarr_format must be 2 or 3, got {zarr_format}")  # pragma: no cover


def _no_match(data: object) -> ValueError:
    return ValueError(f"No Zarr data type found that matches {data!r}")


def _native_dtype_index(
    registry: DataTypeRegistry,
) -> dict[type[TBaseDType], list[type[ZDType[TBaseDType, TBaseScalar]]]]:
    """
    Index a registry by the NumPy dtype class that each data type wraps. The index is small and
    cheap to build, and is rebuilt per call so the registry itself stays a plain mapping.
    """
    index: dict[type[TBaseDType], list[type[ZDType[TBaseDType, TBaseScalar]]]] = defaultdict(list)
    for cls in registry.values():
        index[cls.dtype_cls].append(cls)
    return index


def _resolve_v3_name(
    name: str, registry: DataTypeRegistry
) -> type[ZDType[TBaseDType, TBaseScalar]] | None:
    """Resolve a Zarr V3 data type name (canonical, alias, or parametric) to its data type."""
    if name in registry:
        return registry[name]
    for cls in registry.values():
        if name in cls._aliases:
            return cls
        pattern = cls._zarr_v3_name_pattern
        if pattern is not None and pattern.match(name):
            return cls
    return None


def _match_json_v3(
    data: DTypeJSON, registry: DataTypeRegistry
) -> ZDType[TBaseDType, TBaseScalar]:
    if isinstance(data, str):
        name: object = data
    elif isinstance(data, Mapping) and "name" in data:
        name = data["name"]
    else:
        name = None
    if isinstance(name, str):
        cls = _resolve_v3_name(name, registry)
        if cls is not None:
            with contextlib.suppress(DataTypeValidationError):
                return cls.from_json(data, zarr_format=3)
    raise _no_match(data)


def _match_json_v2(
    data: DTypeJSON, registry: DataTypeRegistry
) -> ZDType[TBaseDType, TBaseScalar]:
    if not (isinstance(data, Mapping) and "name" in data and "object_codec_id" in data):
        raise _no_match(data)
    name = data["name"]
    object_codec_id = data["object_codec_id"]
    if object_codec_id is not None:
        # Object-codec-backed data types (variable-length strings/bytes) are identified by the
        # object codec id rather than the (always "|O") name.
        for cls in registry.values():
            if cls.object_codec_id == object_codec_id:
                with contextlib.suppress(DataTypeValidationError):
                    return cls.from_json(data, zarr_format=2)
        raise _no_match(data)
    if isinstance(name, str):
        # First try interpreting the name as a NumPy type string (the usual Zarr V2 case). This
        # also accepts wrong-but-parsable spellings (e.g. ">u1", which NumPy normalizes to "|u1");
        # in strict mode such non-canonical names are rejected.
        native_dtype: TBaseDType | None
        try:
            native_dtype = np.dtype(name)
        except TypeError:
            native_dtype = None
        if native_dtype is not None:
            try:
                zdtype = match_dtype(native_dtype, registry=registry)
            except ValueError:
                zdtype = None
            if zdtype is not None:
                if _resolution_mode() == "strict":
                    canonical = zdtype.to_json(zarr_format=2)["name"]
                    if name != canonical:
                        raise ValueError(
                            f"The Zarr V2 data type name {name!r} is not spec-compliant; the "
                            f"canonical name for this data type is {canonical!r}. Set the "
                            "'data_type_resolution' config option to 'compatible' to read it anyway."
                        )
                return zdtype
        # Fall back to interpreting the name as a registered data type name. This covers data types
        # (e.g. parameter-free custom data types) whose Zarr V2 name is their registered name rather
        # than a NumPy type string.
        named_cls = _resolve_v3_name(name, registry)
        if named_cls is not None:
            with contextlib.suppress(DataTypeValidationError):
                return named_cls.from_json(data, zarr_format=2)
        raise _no_match(data)
    # Otherwise the name is a structured data type descriptor (a sequence of fields), which the
    # raw-bytes / structured data types (NumPy VoidDType) know how to parse.
    for cls in _native_dtype_index(registry).get(cast("type[TBaseDType]", np.dtypes.VoidDType), []):
        with contextlib.suppress(DataTypeValidationError):
            return cls.from_json(data, zarr_format=2)
    raise _no_match(data)


def _resolution_mode() -> str:
    """The configured data type resolution mode: ``"strict"`` or ``"compatible"``."""
    from zarr.core.config import config

    return str(config.get("data_type_resolution"))
