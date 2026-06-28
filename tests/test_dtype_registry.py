from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import pytest

from tests.conftest import skip_object_dtype
from zarr.core.dtype import (
    AnyDType,
    DataTypeRegistry,
    TBaseDType,
    TBaseScalar,
    get_data_type_from_json,
    load_data_type_entrypoints,
    match_dtype,
    match_json,
    register_data_type,
    unregister_data_type,
)
from zarr.core.dtype.common import unpack_dtype_json
from zarr.dtype import (  # type: ignore[attr-defined]
    Bool,
    FixedLengthUTF32,
    Int16,
    RawBytes,
    Struct,
    UInt8,
    VariableLengthBytes,
    VariableLengthUTF8,
    ZDType,
    data_type_registry,
    parse_data_type,
    parse_dtype,
)

if TYPE_CHECKING:
    from zarr.core.common import ZarrFormat

from .test_dtype.conftest import zdtype_examples


@pytest.fixture
def data_type_registry_fixture() -> DataTypeRegistry:
    return {}


class TestRegistry:
    @staticmethod
    def test_register(data_type_registry_fixture: DataTypeRegistry) -> None:
        """
        Test that registering a dtype in a data type registry works.
        """
        register_data_type(Bool, registry=data_type_registry_fixture)
        assert data_type_registry_fixture[Bool._zarr_v3_name] == Bool
        assert isinstance(match_dtype(np.dtype("bool"), registry=data_type_registry_fixture), Bool)

    @staticmethod
    def test_override(data_type_registry_fixture: DataTypeRegistry) -> None:
        """
        Test that registering a new dtype with the same name works (overriding the previous one).
        """
        register_data_type(Bool, registry=data_type_registry_fixture)

        class NewBool(Bool):
            def default_scalar(self) -> np.bool_:
                return np.True_

        register_data_type(NewBool, registry=data_type_registry_fixture)
        assert isinstance(
            match_dtype(np.dtype("bool"), registry=data_type_registry_fixture), NewBool
        )

    @staticmethod
    @pytest.mark.parametrize(
        ("wrapper_cls", "dtype_str"), [(Bool, "bool"), (FixedLengthUTF32, "|U4")]
    )
    def test_match_dtype(
        data_type_registry_fixture: DataTypeRegistry,
        wrapper_cls: type[ZDType[TBaseDType, TBaseScalar]],
        dtype_str: str,
    ) -> None:
        """
        Test that match_dtype resolves a numpy dtype into an instance of the correspond wrapper for that dtype.
        """
        register_data_type(wrapper_cls, registry=data_type_registry_fixture)
        assert isinstance(
            match_dtype(np.dtype(dtype_str), registry=data_type_registry_fixture), wrapper_cls
        )

    @staticmethod
    def test_match_dtype_string_na_object_error(
        data_type_registry_fixture: DataTypeRegistry,
    ) -> None:
        register_data_type(VariableLengthUTF8, registry=data_type_registry_fixture)  # type: ignore[arg-type]
        dtype: np.dtype[Any] = np.dtypes.StringDType(na_object=None)
        with pytest.raises(ValueError, match=r"Zarr data type resolution from StringDType.*failed"):
            match_dtype(dtype, registry=data_type_registry_fixture)

    @staticmethod
    def test_unregistered_dtype(data_type_registry_fixture: DataTypeRegistry) -> None:
        """
        Test that match_dtype raises an error if the dtype is not registered.
        """
        outside_dtype_name = "int8"
        outside_dtype = np.dtype(outside_dtype_name)
        msg = f"No Zarr data type found that matches dtype '{outside_dtype!r}'"
        with pytest.raises(ValueError, match=re.escape(msg)):
            match_dtype(outside_dtype, registry=data_type_registry_fixture)

        with pytest.raises(KeyError):
            data_type_registry_fixture[outside_dtype_name]

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("zdtype", zdtype_examples)
    def test_registered_dtypes_match_dtype(zdtype: ZDType[TBaseDType, TBaseScalar]) -> None:
        """
        Test that the registered dtypes can be retrieved from the registry.
        """
        skip_object_dtype(zdtype)
        assert match_dtype(zdtype.to_native_dtype()) == zdtype

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("zdtype", zdtype_examples)
    def test_registered_dtypes_match_json(
        zdtype: ZDType[TBaseDType, TBaseScalar], zarr_format: ZarrFormat
    ) -> None:
        assert (
            match_json(zdtype.to_json(zarr_format=zarr_format), zarr_format=zarr_format) == zdtype
        )

    @staticmethod
    @pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
    @pytest.mark.parametrize("zdtype", zdtype_examples)
    def test_match_dtype_unique(
        zdtype: ZDType[Any, Any],
        data_type_registry_fixture: DataTypeRegistry,
        zarr_format: ZarrFormat,
    ) -> None:
        """
        Test that the match_dtype method uniquely specifies a registered data type. We create a local registry
        that excludes the data type class being tested, and ensure that an instance of the wrapped data type
        fails to match anything in the registry
        """
        skip_object_dtype(zdtype)
        for _cls in get_args(AnyDType):
            if _cls is not type(zdtype):
                register_data_type(_cls, registry=data_type_registry_fixture)

        dtype_instance = zdtype.to_native_dtype()

        msg = f"No Zarr data type found that matches dtype '{dtype_instance!r}'"
        with pytest.raises(ValueError, match=re.escape(msg)):
            match_dtype(dtype_instance, registry=data_type_registry_fixture)

        instance_dict = zdtype.to_json(zarr_format=zarr_format)
        msg = f"No Zarr data type found that matches {instance_dict!r}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            match_json(instance_dict, zarr_format=zarr_format, registry=data_type_registry_fixture)


@pytest.mark.usefixtures("set_path")
def test_entrypoint_dtype(zarr_format: ZarrFormat) -> None:
    from package_with_entrypoint import TestDataType

    load_data_type_entrypoints()
    instance = TestDataType()
    dtype_json = instance.to_json(zarr_format=zarr_format)
    assert get_data_type_from_json(dtype_json, zarr_format=zarr_format) == instance
    unregister_data_type(TestDataType._zarr_v3_name)


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize("data_type", zdtype_examples, ids=str)
@pytest.mark.parametrize("json_style", [(2, "internal"), (2, "metadata"), (3, None)], ids=str)
@pytest.mark.parametrize(
    "dtype_parser_func", [parse_dtype, parse_data_type], ids=["parse_dtype", "parse_data_type"]
)
def test_parse_data_type(
    data_type: ZDType[Any, Any],
    json_style: tuple[ZarrFormat, None | Literal["internal", "metadata"]],
    dtype_parser_func: Any,
) -> None:
    """
    Test the parsing of data types into ZDType instances.

    This function tests the ability of `dtype_parser_func` to correctly
    interpret and parse data type specifications into `ZDType` instances
    according to the specified Zarr format and JSON style.

    Parameters
    ----------
    data_type : ZDType[Any, Any]
        The data type to be tested for parsing.
    json_style : tuple[ZarrFormat, None or Literal["internal", "metadata"]]
        A tuple specifying the Zarr format version and the JSON style
        for Zarr V2 2. For Zarr V2 there are 2 JSON styles: "internal", and
        "metadata". The internal style takes the form {"name": <data type identifier>, "object_codec_id": <object codec id>},
        while the metadata style is just <data type identifier>.
    dtype_parser_func : Any
        The function to be tested for parsing the data type. This is necessary for compatibility
        reasons, as we support multiple functions that perform the same data type parsing operation.
    """
    zarr_format, style = json_style
    dtype_spec: Any

    if zarr_format == 2:
        dtype_spec = data_type.to_json(zarr_format=zarr_format)
        if style == "internal":
            pass
        elif style == "metadata":
            dtype_spec = unpack_dtype_json(dtype_spec)
        else:
            raise ValueError(f"Invalid zarr v2 json style: {style}")
    else:
        dtype_spec = data_type.to_json(zarr_format=zarr_format)

    if dtype_spec == "|O":
        # The object data type on its own is ambiguous and should fail to resolve.
        msg = "Zarr data type resolution from object failed."
        with pytest.raises(ValueError, match=msg):
            dtype_parser_func(dtype_spec, zarr_format=zarr_format)
    else:
        observed = dtype_parser_func(dtype_spec, zarr_format=zarr_format)
        assert observed == data_type


# The complete alias surface across every built-in data type. Aliases are alternative Zarr V3
# names accepted on input; the canonical ``_zarr_v3_name`` is always what gets written out. Most
# data types have no aliases (an empty ``_aliases``). Update this mapping when adding aliases.
EXPECTED_ALIASES: dict[str, tuple[str, ...]] = {
    "string": ("str",),
    "variable_length_bytes": ("bytes",),
    "struct": ("structured",),
}


def test_alias_surface_is_complete() -> None:
    """Every registered data type's declared aliases match the documented alias surface."""
    observed = {
        cls._zarr_v3_name: cls._aliases for cls in data_type_registry.values() if cls._aliases
    }
    assert observed == EXPECTED_ALIASES


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    ("alias", "expected_cls"),
    [
        ("str", VariableLengthUTF8),
        ("string", VariableLengthUTF8),
        ("bytes", VariableLengthBytes),
    ],
)
def test_v3_name_alias_resolves(alias: str, expected_cls: type[ZDType[Any, Any]]) -> None:
    """A Zarr V3 name alias resolves to its data type, and the data type writes the canonical name."""
    resolved = get_data_type_from_json(alias, zarr_format=3)
    assert isinstance(resolved, expected_cls)
    # Aliases are input-only: serialization always emits the canonical name, never the alias.
    assert resolved.to_json(zarr_format=3) == expected_cls._zarr_v3_name
    assert resolved.to_json(zarr_format=3) != alias or alias == expected_cls._zarr_v3_name


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
def test_v3_name_alias_parametrized() -> None:
    """The ``structured`` legacy name resolves to ``Struct``, which writes ``struct``."""
    data = {"name": "structured", "configuration": {"fields": [["a", "int8"]]}}
    resolved = get_data_type_from_json(data, zarr_format=3)
    assert isinstance(resolved, Struct)
    assert resolved.to_json(zarr_format=3)["name"] == "struct"


@pytest.mark.filterwarnings("ignore::zarr.core.dtype.common.UnstableSpecificationWarning")
@pytest.mark.parametrize(("spec_name", "length"), [("r8", 1), ("r16", 2), ("r64", 8)])
def test_raw_bytes_v3_spec_name(spec_name: str, length: int) -> None:
    """The Zarr V3 core spec raw name ``r<N>`` (N bits) is accepted on input as RawBytes."""
    resolved = get_data_type_from_json(spec_name, zarr_format=3)
    assert isinstance(resolved, RawBytes)
    assert resolved.length == length
    # Aliases are input-only: RawBytes always writes its canonical configuration form.
    assert resolved.to_json(zarr_format=3) == {
        "name": "raw_bytes",
        "configuration": {"length_bytes": length},
    }


@pytest.mark.parametrize("bad_name", ["r12", "r0", "r", "rabc", "r8x"])
def test_raw_bytes_v3_spec_name_invalid(bad_name: str) -> None:
    """Raw spec names with a non-positive or non-multiple-of-8 bit count do not resolve."""
    with pytest.raises(ValueError, match="No Zarr data type found"):
        get_data_type_from_json(bad_name, zarr_format=3)


@pytest.mark.parametrize("mode", ["strict", "compatible"])
def test_v2_wrong_but_parsable_typestring(mode: str) -> None:
    """
    A wrong-but-parsable Zarr V2 type string (here ``">u1"``, which NumPy accepts but normalizes
    to ``"|u1"``) is interpreted in compatibility mode and rejected in strict mode.
    """
    from zarr.core.config import config

    data = {"name": ">u1", "object_codec_id": None}
    with config.set({"data_type_resolution": mode}):
        if mode == "compatible":
            assert isinstance(get_data_type_from_json(data, zarr_format=2), UInt8)
        else:
            with pytest.raises(ValueError, match="not spec-compliant"):
                get_data_type_from_json(data, zarr_format=2)


@pytest.mark.parametrize("mode", ["strict", "compatible"])
def test_v2_canonical_typestring_both_modes(mode: str) -> None:
    """Canonical Zarr V2 type strings resolve in both modes, including legitimate byte order."""
    from zarr.core.config import config

    with config.set({"data_type_resolution": mode}):
        assert isinstance(
            get_data_type_from_json({"name": "|u1", "object_codec_id": None}, zarr_format=2), UInt8
        )
        # A byte-order prefix on a multibyte type is canonical, not "wrong-but-parsable".
        assert isinstance(
            get_data_type_from_json({"name": ">i2", "object_codec_id": None}, zarr_format=2), Int16
        )
