from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypedDict, cast

if TYPE_CHECKING:
    from typing import NotRequired, Self

from zarr.abc.metadata import Metadata
from zarr.core.common import (
    JSON,
    NamedConfig,
    parse_named_configuration,
)
from zarr.registry import get_chunk_key_encoding_class, register_chunk_key_encoding

SeparatorLiteral = Literal[".", "/"]


def parse_separator(data: JSON) -> SeparatorLiteral:
    if data not in (".", "/"):
        raise ValueError(f"Expected an '.' or '/' separator. Got {data} instead.")
    return cast("SeparatorLiteral", data)


class ChunkKeyEncodingParams(TypedDict):
    name: Literal["v2", "default"]
    separator: NotRequired[SeparatorLiteral]


@dataclass(frozen=True)
class ChunkKeyEncoding(ABC, Metadata):
    """
    Defines how chunk coordinates are mapped to store keys.

    Subclasses must define a class variable `name` and implement `encode_chunk_key`.
    """

    name: ClassVar[str]

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        _, config_parsed = parse_named_configuration(data, require_configuration=False)
        return cls(**config_parsed or {})

    def to_dict(self) -> dict[str, JSON]:
        return {"name": self.name, "configuration": super().to_dict()}

    def decode_chunk_key(self, chunk_key: str) -> tuple[int, ...]:
        """
        Optional: decode a chunk key string into chunk coordinates.
        Not required for normal operation; override if needed for testing or debugging.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement decode_chunk_key.")

    def supports_decode(self) -> bool:
        """
        Whether this encoding can decode chunk keys back into coordinates.

        True when ``decode_chunk_key`` is overridden (as it is for the built-in ``default`` and
        ``v2`` encodings). Callers that need to recognize chunk keys -- e.g. to validate or filter
        store keys without enumerating the whole chunk grid -- can use this to decide whether
        [`is_chunk_key`][zarr.core.chunk_key_encodings.ChunkKeyEncoding.is_chunk_key] is usable.
        """
        return type(self).decode_chunk_key is not ChunkKeyEncoding.decode_chunk_key

    def is_chunk_key(self, key: str, *, grid_shape: tuple[int, ...]) -> bool:
        """
        Return whether ``key`` is a valid chunk key for a chunk grid of shape ``grid_shape``.

        A key is valid when it is a well-formed, *canonical* encoding of chunk coordinates of the
        right dimensionality (``len(grid_shape)``) whose coordinates all fall within the grid
        (``0 <= coord < grid_shape[dim]``). Canonical means the key round-trips:
        ``encode_chunk_key(decode_chunk_key(key)) == key``, so non-canonical strings such as a
        zero-padded ``"c/01"`` are rejected, as are metadata documents and foreign keys that happen
        to share the array's prefix.

        This is O(1) in the number of stored chunks, so it can classify store keys discovered by
        listing without materializing the chunk grid -- the key primitive for streaming operations
        over arrays with very large numbers of chunks. Requires
        [`supports_decode`][zarr.core.chunk_key_encodings.ChunkKeyEncoding.supports_decode]; raises
        ``NotImplementedError`` otherwise.

        Parameters
        ----------
        key : str
            The candidate chunk key, relative to the array's path.
        grid_shape : tuple[int, ...]
            The number of chunks along each dimension of the (top-level / stored-object) chunk
            grid. For a sharded array this is the shard grid, since shards are the stored objects.

        Returns
        -------
        bool
        """
        ndim = len(grid_shape)
        # A zero-dimensional array stores its single chunk under a special key ("c" for the
        # default encoding, "0" for v2) that does not decode back to an empty coordinate tuple.
        if ndim == 0:
            return key == self.encode_chunk_key(())
        try:
            coords = self.decode_chunk_key(key)
        except (ValueError, IndexError):
            return False
        if len(coords) != ndim or self.encode_chunk_key(coords) != key:
            return False
        return all(0 <= coord < size for coord, size in zip(coords, grid_shape, strict=True))

    @abstractmethod
    def encode_chunk_key(self, chunk_coords: tuple[int, ...]) -> str:
        """
        Encode chunk coordinates into a chunk key string.
        Must be implemented by subclasses.
        """


type ChunkKeyEncodingLike = (
    dict[str, JSON] | ChunkKeyEncodingParams | ChunkKeyEncoding | NamedConfig[str, Any]
)


@dataclass(frozen=True)
class DefaultChunkKeyEncoding(ChunkKeyEncoding):
    name: ClassVar[Literal["default"]] = "default"
    separator: SeparatorLiteral = "/"

    def __post_init__(self) -> None:
        separator_parsed = parse_separator(self.separator)
        object.__setattr__(self, "separator", separator_parsed)

    def decode_chunk_key(self, chunk_key: str) -> tuple[int, ...]:
        if chunk_key == "c":
            return ()
        # Keys are "c" followed by the separator and the separator-joined coordinates,
        # e.g. "c/0/1" or "c.0.1". Strip the leading "c<separator>" before splitting.
        prefix = "c" + self.separator
        if not chunk_key.startswith(prefix):
            raise ValueError(f"Invalid chunk key {chunk_key!r} for {self.name} encoding.")
        return tuple(int(part) for part in chunk_key[len(prefix) :].split(self.separator))

    def encode_chunk_key(self, chunk_coords: tuple[int, ...]) -> str:
        return self.separator.join(map(str, ("c",) + chunk_coords))


@dataclass(frozen=True)
class V2ChunkKeyEncoding(ChunkKeyEncoding):
    name: ClassVar[Literal["v2"]] = "v2"
    separator: SeparatorLiteral = "."

    def __post_init__(self) -> None:
        separator_parsed = parse_separator(self.separator)
        object.__setattr__(self, "separator", separator_parsed)

    def decode_chunk_key(self, chunk_key: str) -> tuple[int, ...]:
        return tuple(map(int, chunk_key.split(self.separator)))

    def encode_chunk_key(self, chunk_coords: tuple[int, ...]) -> str:
        chunk_identifier = self.separator.join(map(str, chunk_coords))
        return "0" if chunk_identifier == "" else chunk_identifier


def parse_chunk_key_encoding(data: ChunkKeyEncodingLike) -> ChunkKeyEncoding:
    """
    Take an implicit specification of a chunk key encoding and parse it into a ChunkKeyEncoding object.
    """
    if isinstance(data, ChunkKeyEncoding):
        return data

    # handle ChunkKeyEncodingParams
    if "name" in data and "separator" in data:
        data = {"name": data["name"], "configuration": {"separator": data["separator"]}}  # type: ignore[typeddict-item]

    # Now must be a named config
    data = cast("dict[str, JSON]", data)

    name_parsed, _ = parse_named_configuration(data, require_configuration=False)
    try:
        chunk_key_encoding = get_chunk_key_encoding_class(name_parsed).from_dict(data)
    except KeyError as e:
        raise ValueError(f"Unknown chunk key encoding: {e.args[0]!r}") from e

    return chunk_key_encoding


register_chunk_key_encoding("default", DefaultChunkKeyEncoding)
register_chunk_key_encoding("v2", V2ChunkKeyEncoding)
