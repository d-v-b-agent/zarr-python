from __future__ import annotations

import pytest

import zarr
from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding, V2ChunkKeyEncoding
from zarr.storage import MemoryStore


@pytest.mark.parametrize("separator", [".", "/"])
@pytest.mark.parametrize("coords", [(), (0,), (3,), (1, 2), (10, 0, 7)])
def test_default_encoding_round_trips(separator: str, coords: tuple[int, ...]) -> None:
    enc = DefaultChunkKeyEncoding(separator=separator)  # type: ignore[arg-type]
    key = enc.encode_chunk_key(coords)
    assert enc.decode_chunk_key(key) == coords


@pytest.mark.parametrize("separator", [".", "/"])
@pytest.mark.parametrize("coords", [(0,), (3,), (1, 2), (10, 0, 7)])
def test_v2_encoding_round_trips(separator: str, coords: tuple[int, ...]) -> None:
    enc = V2ChunkKeyEncoding(separator=separator)  # type: ignore[arg-type]
    key = enc.encode_chunk_key(coords)
    assert enc.decode_chunk_key(key) == coords


@pytest.mark.parametrize(
    "encoding",
    [DefaultChunkKeyEncoding(separator="/"), V2ChunkKeyEncoding(separator=".")],
)
def test_supports_decode(encoding: DefaultChunkKeyEncoding | V2ChunkKeyEncoding) -> None:
    assert encoding.supports_decode() is True


def test_default_decode_rejects_garbage() -> None:
    enc = DefaultChunkKeyEncoding(separator="/")
    for bad in ["zarr.json", "c/x", "0/0", "cc/0", "c/"]:
        with pytest.raises(ValueError):
            enc.decode_chunk_key(bad)


def test_encoding_is_chunk_key_grid_bounds() -> None:
    enc = DefaultChunkKeyEncoding(separator="/")
    grid = (4, 3)
    assert enc.is_chunk_key("c/0/0", grid_shape=grid)
    assert enc.is_chunk_key("c/3/2", grid_shape=grid)  # last cell
    assert not enc.is_chunk_key("c/4/0", grid_shape=grid)  # row out of bounds
    assert not enc.is_chunk_key("c/0/3", grid_shape=grid)  # col out of bounds
    assert not enc.is_chunk_key("c/0", grid_shape=grid)  # wrong dimensionality
    assert not enc.is_chunk_key("c/00/0", grid_shape=grid)  # non-canonical (zero padded)
    assert not enc.is_chunk_key("c/-1/0", grid_shape=grid)  # negative
    assert not enc.is_chunk_key("zarr.json", grid_shape=grid)  # metadata document
    assert not enc.is_chunk_key("foreign", grid_shape=grid)  # foreign key


def test_encoding_is_chunk_key_scalar() -> None:
    # A zero-dimensional array stores its single chunk under a special key.
    assert DefaultChunkKeyEncoding(separator="/").is_chunk_key("c", grid_shape=())
    assert not DefaultChunkKeyEncoding(separator="/").is_chunk_key("c/0", grid_shape=())
    assert V2ChunkKeyEncoding(separator=".").is_chunk_key("0", grid_shape=())


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_metadata_is_chunk_key(zarr_format: int) -> None:
    g = zarr.open_group(MemoryStore(), mode="w", zarr_format=zarr_format)
    arr = g.create_array("d", shape=(100, 80), chunks=(10, 20), dtype="int64")
    m = arr.metadata
    enc = m.chunk_key_encoding

    assert m.is_chunk_key(enc.encode_chunk_key((0, 0)))
    assert m.is_chunk_key(enc.encode_chunk_key((9, 3)))  # last chunk: ceil(100/10)-1, ceil(80/20)-1
    assert not m.is_chunk_key(enc.encode_chunk_key((10, 0)))  # out of bounds
    assert not m.is_chunk_key(enc.encode_chunk_key((0,)))  # wrong dimensionality
    assert not m.is_chunk_key("zarr.json")
    assert not m.is_chunk_key(".zarray")
    assert not m.is_chunk_key("not_a_chunk_key")


def test_metadata_is_chunk_key_sharded() -> None:
    # For a sharded array the stored objects are shards, keyed over the shard grid.
    g = zarr.open_group(MemoryStore(), mode="w", zarr_format=3)
    arr = g.create_array("s", shape=(100,), chunks=(10,), shards=(50,), dtype="int64")
    m = arr.metadata
    assert m._stored_object_grid_shape == (2,)  # ceil(100 / 50) shards
    enc = m.chunk_key_encoding
    assert m.is_chunk_key(enc.encode_chunk_key((0,)))
    assert m.is_chunk_key(enc.encode_chunk_key((1,)))
    assert not m.is_chunk_key(enc.encode_chunk_key((2,)))  # only 2 shards exist
