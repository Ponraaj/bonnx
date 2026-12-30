"""Zero-dependency Python SDK for `bonnx` (stdlib `ctypes` only).

All public functions, classes, and JSON payload schemas are strictly typed and
compatible with Python 3.9+.

Example:
    ```python
    import bonnx

    with bonnx.Session.open("model.onnx") as sess:
        print(sess.metadata["producer_name"], sess.inputs, sess.outputs)
        out = sess.run({"x": bonnx.Tensor.f32([1.0, 2.0, 3.0], [1, 3])})
    ```
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import json
import os
import pathlib
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Callable, Dict, Final, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, TypedDict, Union, cast

__all__ = [
    "BonnxError",
    "BonnxErrorCode",
    "BundleKind",
    "BundleMeta",
    "BytesOrPath",
    "DTYPE_CODES",
    "DEFAULT_HF_ENDPOINT",
    "ERROR_MESSAGES",
    "Embedder",
    "ExternalWeights",
    "ExternalWeightsInput",
    "HubDType",
    "HubError",
    "HubModel",
    "ModelCheckResult",
    "ModelInspectInfo",
    "ModelMetadata",
    "OpsetInfo",
    "PathLike",
    "Reranker",
    "Runtime",
    "Session",
    "SessionOptions",
    "Tensor",
    "TensorDType",
    "TensorInfo",
    "TensorInput",
    "TopKHit",
    "ValueInfo",
    "check",
    "decode",
    "decode_tensor_pack",
    "decode_value_pack",
    "encode_external_pack",
    "encode_name_list",
    "encode_tensor_pack",
    "encode_value_pack",
    "inspect",
    "list_hub_files",
    "load_from_hub",
    "meta",
    "op_count",
    "select_onnx_file",
    "tokenize",
    "top_k",
    "version",
]

BonnxErrorCode = Literal[-1, -2, -3, -4, -5, -6, -7, -8]
"""Literal union of known negative return codes produced by `bonnx_lib`."""

BundleKind = Union[Literal["embed", "rerank"], str]
"""Task kind recorded inside a `.bonnx` bundle metadata section."""

PathLike = Union[str, pathlib.Path]
"""Accepted filesystem path input."""

BytesOrPath = Union[bytes, bytearray, PathLike]
"""Raw bytes or filesystem path to a model, tokenizer, bundle, or weight file."""

ExternalWeights = Tuple[str, BytesOrPath]
"""External weight pair `(filename, path_or_bytes)` referenced by an ONNX graph."""

ExternalWeightsInput = Union[ExternalWeights, Sequence[ExternalWeights], Mapping[str, BytesOrPath]]
"""Single or multi-shard external weight data accepted by `Session.open`."""

TensorDType = Literal[
    "f32", "u8", "i8", "u16", "i16", "i32", "i64", "string", "bool",
    "f16", "f64", "u32", "u64", "complex64", "complex128", "bf16",
    "f8e4m3fn", "f8e4m3fnuz", "f8e5m2", "f8e5m2fnuz",
    "u4", "i4", "f4e2m1", "f8e8m0", "u2", "i2", "f6e2m3", "f6e3m2",
]

DTYPE_CODES: Final[Dict[str, int]] = {
    "f32": 1, "u8": 2, "i8": 3, "u16": 4, "i16": 5, "i32": 6,
    "i64": 7, "string": 8, "bool": 9, "f16": 10, "f64": 11,
    "u32": 12, "u64": 13, "complex64": 14, "complex128": 15, "bf16": 16,
    "f8e4m3fn": 17, "f8e4m3fnuz": 18, "f8e5m2": 19, "f8e5m2fnuz": 20,
    "u4": 21, "i4": 22, "f4e2m1": 23, "f8e8m0": 24,
    "u2": 25, "i2": 26, "f6e2m3": 27, "f6e3m2": 28,
}


class TensorInfo(TypedDict, total=False):
    """Normalized graph input or output metadata following ONNX `ValueInfoProto` (`-1` marks a dynamic dimension)."""

    name: str
    dtype: str
    onnx_dtype: int
    shape: List[int]
    kind: str
    dim_params: List[str]
    unknown_rank: bool
    doc_string: str


ValueInfo = TensorInfo


class ModelMetadata(TypedDict):
    """ONNX `ModelProto` metadata exposed on an open `Session`."""

    ir_version: int
    producer_name: str
    producer_version: str
    domain: str
    model_version: int
    doc_string: str
    graph_name: str
    opsets: List[OpsetInfo]
    metadata: Dict[str, str]


@dataclass(frozen=True)
class SessionOptions:
    """Execution options for `Session.open` / `Session.from_hub`."""

    execution_mode: Literal["parallel", "sequential"] = "parallel"

TopKHit = Tuple[int, float]
"""Ranked cosine similarity result: `(row_index, cosine_score)`."""

ERROR_MESSAGES: Final[Mapping[BonnxErrorCode, str]] = {
    -1: "malformed UTF-8 or JSON input",
    -2: "output buffer too small",
    -3: "malformed ONNX protobuf or .bonnx bundle",
    -4: "unsupported operator or dtype",
    -5: "runtime or tensor error",
    -6: "tokenizer error",
    -7: "missing expected output tensor",
    -8: "invalid, stale, or already-freed handle",
}
"""Human-readable descriptions for every known `BonnxErrorCode`."""


class OpsetInfo(TypedDict):
    """ONNX opset domain/version entry returned inside `ModelInspectInfo`."""

    domain: str
    version: int


class ModelInspectInfo(TypedDict):
    """Structural summary returned by `inspect` (`bonnx_inspect_json`)."""

    bytes: int
    ir_version: int
    producer_name: str
    producer_version: str
    opsets: List[OpsetInfo]
    nodes: int
    initializers: int
    value_info: int
    functions: int


class ModelCheckResult(TypedDict):
    """Validation report returned by `check` (`bonnx_check_json`)."""

    ok: bool
    node_count: int
    implemented_nodes: int
    unsupported_nodes: int
    unknown_nodes: int
    errors: List[str]
    warnings: List[str]


class BundleMeta(TypedDict):
    """Metadata JSON header stored uncompressed in `.bonnx` section `kind = 1`."""

    name: str
    kind: BundleKind
    max_length: int
    normalize: bool
    output_name: str
    dim: int


class BonnxError(RuntimeError):
    """Typed error raised on negative `bonnx` ABI return codes or closed handles.

    Attributes:
        code: Negative integer ABI return code (`-1` to `-8`, or unknown future code).
    """

    code: int

    def __init__(self, code: int, context: str = "") -> None:
        self.code = int(code)
        msg = ERROR_MESSAGES.get(cast(BonnxErrorCode, self.code), f"error code {self.code}")
        prefix = f"bonnx: {context}: " if context else "bonnx: "
        super().__init__(f"{prefix}{msg} ({self.code})")


def _read_bytes(source: BytesOrPath) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, bytearray):
        return bytes(source)
    return pathlib.Path(source).read_bytes()


def _default_lib_path() -> pathlib.Path:
    lib_name = "libbonnx.dylib" if sys.platform == "darwin" else "libbonnx.so"
    env_path = os.environ.get("BONNX_LIB")
    if env_path:
        return pathlib.Path(env_path)
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parent / "_lib" / lib_name,
        here.parents[4] / lib_name,
        pathlib.Path.home() / ".local" / "lib" / lib_name,
        pathlib.Path("/usr/local/lib") / lib_name,
        pathlib.Path("/usr/lib") / lib_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return pathlib.Path(lib_name)


def _load_lib(lib_path: Optional[PathLike] = None) -> ctypes.CDLL:
    path = pathlib.Path(lib_path) if lib_path is not None else _default_lib_path()
    lib = ctypes.CDLL(str(path))
    u8p = ctypes.c_char_p
    u32p = ctypes.POINTER(ctypes.c_uint32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.bonnx_version.argtypes = []
    lib.bonnx_version.restype = ctypes.c_uint32
    lib.bonnx_op_count.argtypes = []
    lib.bonnx_op_count.restype = ctypes.c_uint32
    lib.bonnx_inspect_json.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_inspect_json.restype = ctypes.c_int64
    lib.bonnx_check_json.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_check_json.restype = ctypes.c_int64
    lib.bonnx_bundle_meta_json.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_bundle_meta_json.restype = ctypes.c_int64
    lib.bonnx_tokenize_ids.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, ctypes.c_uint32, i64p, ctypes.c_size_t]
    lib.bonnx_tokenize_ids.restype = ctypes.c_int64
    lib.bonnx_decode_ids.argtypes = [u8p, ctypes.c_size_t, i64p, ctypes.c_size_t, ctypes.c_uint32, u8p, ctypes.c_size_t]
    lib.bonnx_decode_ids.restype = ctypes.c_int64

    lib.bonnx_embedder_open.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.bonnx_embedder_open.restype = ctypes.c_uint64
    lib.bonnx_embedder_open_bundle.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.bonnx_embedder_open_bundle.restype = ctypes.c_uint64
    lib.bonnx_embedder_open_external.argtypes = [
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.bonnx_embedder_open_external.restype = ctypes.c_uint64
    lib.bonnx_embedder_dim.argtypes = [ctypes.c_uint64]
    lib.bonnx_embedder_dim.restype = ctypes.c_int64
    lib.bonnx_embedder_embed_f32.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t, f32p, ctypes.c_size_t]
    lib.bonnx_embedder_embed_f32.restype = ctypes.c_int64
    lib.bonnx_embedder_embed_batch_f32.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t, u32p, ctypes.c_size_t, f32p, ctypes.c_size_t]
    lib.bonnx_embedder_embed_batch_f32.restype = ctypes.c_int64
    lib.bonnx_embedder_embed_and_search_f32.argtypes = [
        ctypes.c_uint64,
        u8p, ctypes.c_size_t,
        f32p, ctypes.c_size_t,
        ctypes.c_uint32,
        u32p, ctypes.c_size_t,
        f32p, ctypes.c_size_t,
    ]
    lib.bonnx_embedder_embed_and_search_f32.restype = ctypes.c_int64
    lib.bonnx_embedder_free.argtypes = [ctypes.c_uint64]
    lib.bonnx_embedder_free.restype = ctypes.c_int32

    lib.bonnx_reranker_open.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.bonnx_reranker_open.restype = ctypes.c_uint64
    lib.bonnx_reranker_open_bundle.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.bonnx_reranker_open_bundle.restype = ctypes.c_uint64
    lib.bonnx_reranker_open_external.argtypes = [
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.bonnx_reranker_open_external.restype = ctypes.c_uint64
    lib.bonnx_reranker_score_f32.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, f32p, ctypes.c_size_t]
    lib.bonnx_reranker_score_f32.restype = ctypes.c_int32
    lib.bonnx_reranker_score_batch_f32.argtypes = [
        ctypes.c_uint64,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u32p, ctypes.c_size_t,
        f32p, ctypes.c_size_t,
    ]
    lib.bonnx_reranker_score_batch_f32.restype = ctypes.c_int64
    lib.bonnx_reranker_free.argtypes = [ctypes.c_uint64]
    lib.bonnx_reranker_free.restype = ctypes.c_int32

    lib.bonnx_cosine_topk_f32.argtypes = [
        f32p, ctypes.c_size_t,
        f32p, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.c_uint32,
        u32p, ctypes.c_size_t,
        f32p, ctypes.c_size_t,
    ]
    lib.bonnx_cosine_topk_f32.restype = ctypes.c_int64

    lib.bonnx_session_open.argtypes = [u8p, ctypes.c_size_t]
    lib.bonnx_session_open.restype = ctypes.c_uint64
    lib.bonnx_session_open_bundle.argtypes = [u8p, ctypes.c_size_t]
    lib.bonnx_session_open_bundle.restype = ctypes.c_uint64
    lib.bonnx_session_open_external.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_session_open_external.restype = ctypes.c_uint64
    lib.bonnx_session_open_external_pack.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_session_open_external_pack.restype = ctypes.c_uint64
    lib.bonnx_session_set_options.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_set_options.restype = ctypes.c_int64
    lib.bonnx_session_metadata_json.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_metadata_json.restype = ctypes.c_int64
    lib.bonnx_session_inputs_json.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_inputs_json.restype = ctypes.c_int64
    lib.bonnx_session_outputs_json.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_outputs_json.restype = ctypes.c_int64
    lib.bonnx_session_run.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_run.restype = ctypes.c_int64
    lib.bonnx_session_run_outputs.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t, u8p, ctypes.c_size_t]
    lib.bonnx_session_run_outputs.restype = ctypes.c_int64
    lib.bonnx_session_run_values.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_run_values.restype = ctypes.c_int64
    lib.bonnx_session_read_output.argtypes = [ctypes.c_uint64, u8p, ctypes.c_size_t]
    lib.bonnx_session_read_output.restype = ctypes.c_int64
    lib.bonnx_session_free.argtypes = [ctypes.c_uint64]
    lib.bonnx_session_free.restype = ctypes.c_int32
    return lib


def _pack_texts(texts: Sequence[str]) -> Tuple[bytes, ctypes.Array[ctypes.c_uint32]]:
    encoded = [t.encode("utf-8") for t in texts]
    lengths = (ctypes.c_uint32 * len(encoded))(*(len(b) for b in encoded))
    return b"".join(encoded), lengths


def _call_json(fn: Callable[[bytes, int, ctypes.Array[ctypes.c_char], int], int], payload: bytes, context: str) -> object:
    cap = 16384
    while True:
        buf = ctypes.create_string_buffer(cap)
        rc = int(fn(payload, len(payload), buf, cap))
        if rc == -2 and cap < 8 * 1024 * 1024:
            cap *= 2
            continue
        if rc < 0:
            raise BonnxError(rc, context)
        return json.loads(buf.raw[:rc].decode("utf-8"))


def _validate_open_args(
    source: Optional[BytesOrPath],
    model: Optional[BytesOrPath],
    tokenizer: Optional[BytesOrPath],
    external: Optional[ExternalWeights],
) -> None:
    if source is not None:
        if model is not None or tokenizer is not None or external is not None:
            raise ValueError("pass either a bundle `source` OR `model=` + `tokenizer=`, not both")
        return
    if model is None or tokenizer is None:
        raise ValueError("pass a bundle `source` or both `model=` and `tokenizer=`")


def version(lib_path: Optional[PathLike] = None) -> int:
    """Return the packed ABI version: `(major << 16) | (minor << 8) | patch`."""
    return int(_load_lib(lib_path).bonnx_version())


def op_count(lib_path: Optional[PathLike] = None) -> int:
    """Return the total number of implemented ONNX v1.24 operator schemas."""
    return int(_load_lib(lib_path).bonnx_op_count())


def inspect(model: BytesOrPath, lib_path: Optional[PathLike] = None) -> ModelInspectInfo:
    """Decode an ONNX model (plain, `.gz`, or `.zst`) and return its metadata summary.

    Raises:
        BonnxError: On malformed model bytes.
    """
    return cast(ModelInspectInfo, _call_json(_load_lib(lib_path).bonnx_inspect_json, _read_bytes(model), "inspect"))


def check(model: BytesOrPath, lib_path: Optional[PathLike] = None) -> ModelCheckResult:
    """Validate an ONNX model or `.bonnx` bundle.

    Checks IR/opset compatibility, graph I/O uniqueness, initializer data integrity,
    control-flow subgraphs, operator coverage, and bundle snapshot/tokenizer integrity.

    Raises:
        BonnxError: On malformed model or bundle bytes.
    """
    return cast(ModelCheckResult, _call_json(_load_lib(lib_path).bonnx_check_json, _read_bytes(model), "check"))


def meta(bundle: BytesOrPath, lib_path: Optional[PathLike] = None) -> BundleMeta:
    """Read the uncompressed metadata JSON section (`kind = 1`) from a `.bonnx` bundle in O(1).

    Raises:
        BonnxError: On invalid bundle magic, version, or metadata JSON.
    """
    return cast(BundleMeta, _call_json(_load_lib(lib_path).bonnx_bundle_meta_json, _read_bytes(bundle), "meta"))


def tokenize(
    tokenizer: BytesOrPath,
    text: str,
    max_length: int = 0,
    lib_path: Optional[PathLike] = None,
) -> List[int]:
    """Tokenize UTF-8 `text` using a HuggingFace `tokenizer.json` file or bytes.

    Args:
        tokenizer: Path or raw UTF-8 bytes of `tokenizer.json`.
        text: Input text to tokenize.
        max_length: Maximum token sequence length (`0` uses default `512`).
        lib_path: Optional path to `libbonnx.so` / `libbonnx.dylib`.

    Returns:
        List of integer token IDs.

    Raises:
        BonnxError: On invalid UTF-8, tokenizer JSON, or buffer overflow.
    """
    lib = _load_lib(lib_path)
    tok_bytes = _read_bytes(tokenizer)
    raw = text.encode("utf-8")
    cap = max(max_length, 512)
    ids = (ctypes.c_int64 * cap)()
    rc = int(lib.bonnx_tokenize_ids(tok_bytes, len(tok_bytes), raw, len(raw), max_length, ids, cap))
    if rc < 0:
        raise BonnxError(rc, "tokenize")
    return [int(ids[i]) for i in range(rc)]


def decode(
    tokenizer: BytesOrPath,
    ids: Sequence[int],
    *,
    skip_special: bool = True,
    lib_path: Optional[PathLike] = None,
) -> str:
    """Decode token IDs back to UTF-8 text using a HuggingFace `tokenizer.json`."""
    lib = _load_lib(lib_path)
    tok_bytes = _read_bytes(tokenizer)
    id_arr = (ctypes.c_int64 * len(ids))(*ids)
    cap = max(256, len(ids) * 16)
    while True:
        buf = ctypes.create_string_buffer(cap)
        rc = int(lib.bonnx_decode_ids(tok_bytes, len(tok_bytes), id_arr, len(ids), 1 if skip_special else 0, buf, cap))
        if rc == -2 and cap < 8 * 1024 * 1024:
            cap *= 2
            continue
        if rc < 0:
            raise BonnxError(rc, "decode")
        return buf.raw[:rc].decode("utf-8")


def top_k(
    query: Sequence[float],
    corpus: Sequence[float],
    dim: int,
    k: int,
    lib_path: Optional[PathLike] = None,
) -> List[TopKHit]:
    """Rank rows of a flat row-major `corpus` (`[n_docs * dim]`) by SIMD cosine similarity.

    Returns:
        List of `(row_index, cosine_score)` tuples sorted by descending similarity.

    Raises:
        BonnxError: On invalid shapes or runtime error.
    """
    lib = _load_lib(lib_path)
    n_docs = len(corpus) // dim
    want = min(k, n_docs)
    q_arr = (ctypes.c_float * len(query))(*query)
    c_arr = (ctypes.c_float * len(corpus))(*corpus)
    out_idx = (ctypes.c_uint32 * max(1, want))()
    out_scores = (ctypes.c_float * max(1, want))()
    rc = int(lib.bonnx_cosine_topk_f32(q_arr, len(query), c_arr, len(corpus), dim, want, out_idx, max(1, want), out_scores, max(1, want)))
    if rc < 0:
        raise BonnxError(rc, "top_k")
    return [(int(out_idx[i]), float(out_scores[i])) for i in range(rc)]


class Embedder:
    """Reusable pure-Blood embedding session (context-manager safe).

    Backed by a generation-tagged `std.hot` handle; calls after `close()` raise
    `BonnxError` with code `-8`.

    Attributes:
        dim: Output embedding vector dimension reported by the session.
    """

    dim: int

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle
        self._closed = False
        self.dim = int(lib.bonnx_embedder_dim(handle))

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        tokenizer_file: str = "tokenizer.json",
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_length: int = 0,
        lib_path: Optional[PathLike] = None,
    ) -> Embedder:
        """Download an embedding model from Hugging Face Hub and open a session."""
        hf = load_from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            include_tokenizer=True,
            tokenizer_file=tokenizer_file,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
        )
        if hf["is_bundle"]:
            return cls.open(hf["model"], max_length=max_length, lib_path=lib_path)
        if "tokenizer" not in hf:
            raise HubError("repository does not contain tokenizer.json (required for Embedder)", repo_id)
        return cls.open(
            model=hf["model"],
            tokenizer=hf["tokenizer"],
            external=hf.get("external"),
            max_length=max_length,
            lib_path=lib_path,
        )

    @classmethod
    def open(
        cls,
        source: Optional[BytesOrPath] = None,
        *,
        model: Optional[BytesOrPath] = None,
        tokenizer: Optional[BytesOrPath] = None,
        external: Optional[ExternalWeights] = None,
        max_length: int = 0,
        lib_path: Optional[PathLike] = None,
    ) -> Embedder:
        """Open an embedding session from a `.bonnx` bundle or separate model/tokenizer inputs.

        Examples:
            `Embedder.open("minilm.bonnx")`
            `Embedder.open(bundle_bytes)`
            `Embedder.open(model="model.onnx", tokenizer="tokenizer.json")`
            `Embedder.open(model="model.onnx", tokenizer="tok.json", external=("weights.bin", "weights.bin"))`
        """
        _validate_open_args(source, model, tokenizer, external)
        lib = _load_lib(lib_path)
        if source is not None:
            data = _read_bytes(source)
            h = int(lib.bonnx_embedder_open_bundle(data, len(data), max_length))
        elif external is not None:
            assert model is not None and tokenizer is not None
            mb = _read_bytes(model)
            tb = _read_bytes(tokenizer)
            nb = external[0].encode("utf-8")
            eb = _read_bytes(external[1])
            h = int(lib.bonnx_embedder_open_external(mb, len(mb), nb, len(nb), eb, len(eb), tb, len(tb), max_length))
        else:
            assert model is not None and tokenizer is not None
            mb = _read_bytes(model)
            tb = _read_bytes(tokenizer)
            h = int(lib.bonnx_embedder_open(mb, len(mb), tb, len(tb), max_length))
        if h == 0:
            raise BonnxError(-3, "Embedder.open")
        return cls(lib, h)

    def embed(self, text: str) -> List[float]:
        """Compute the embedding vector for a single UTF-8 string.

        Raises:
            BonnxError: With code `-8` if closed, or negative ABI code on failure.
        """
        if self._closed:
            raise BonnxError(-8, "embedder is closed")
        cap = self.dim if self.dim > 0 else 4096
        raw = text.encode("utf-8")
        out = (ctypes.c_float * cap)()
        rc = int(self._lib.bonnx_embedder_embed_f32(self._handle, raw, len(raw), out, cap))
        if rc < 0:
            raise BonnxError(rc, "embed")
        return [float(out[i]) for i in range(rc)]

    def embed_batch(self, texts: Iterable[str]) -> List[List[float]]:
        """Compute embeddings for multiple UTF-8 strings in one ABI call.

        Returns:
            List of embedding vectors aligned with input order.

        Raises:
            BonnxError: With code `-8` if closed, or negative ABI code on failure.
        """
        if self._closed:
            raise BonnxError(-8, "embedder is closed")
        items = list(texts)
        if not items:
            return []
        d = self.dim if self.dim > 0 else 4096
        blob, lengths = _pack_texts(items)
        out = (ctypes.c_float * (len(items) * d))()
        rc = int(self._lib.bonnx_embedder_embed_batch_f32(self._handle, blob, len(blob), lengths, len(items), out, len(out)))
        if rc < 0:
            raise BonnxError(rc, "embed_batch")
        row_dim = rc // len(items)
        return [[float(out[r * row_dim + c]) for c in range(row_dim)] for r in range(len(items))]

    def search(self, query: str, corpus: Sequence[float], k: int) -> List[TopKHit]:
        """Embed `query` and rank row-major `corpus` (`[n_docs * dim]`) in one ABI call.

        Returns:
            List of `(row_index, cosine_score)` tuples sorted by descending similarity.

        Raises:
            BonnxError: With code `-8` if closed, or negative ABI code on failure.
        """
        if self._closed:
            raise BonnxError(-8, "embedder is closed")
        n_docs = len(corpus) // self.dim if self.dim > 0 else k
        want = max(1, min(k, n_docs))
        qb = query.encode("utf-8")
        c_arr = (ctypes.c_float * len(corpus))(*corpus)
        out_idx = (ctypes.c_uint32 * want)()
        out_scores = (ctypes.c_float * want)()
        rc = int(self._lib.bonnx_embedder_embed_and_search_f32(self._handle, qb, len(qb), c_arr, len(corpus), want, out_idx, want, out_scores, want))
        if rc < 0:
            raise BonnxError(rc, "search")
        return [(int(out_idx[i]), float(out_scores[i])) for i in range(rc)]

    def close(self) -> None:
        """Release the underlying session handle. Safe to call multiple times."""
        if not self._closed:
            self._closed = True
            self._lib.bonnx_embedder_free(self._handle)

    def __enter__(self) -> Embedder:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()



class Reranker:
    """Reusable pure-Blood cross-encoder reranker (context-manager safe).

    Backed by a generation-tagged `std.hot` handle; calls after `close()` raise
    `BonnxError` with code `-8`.
    """

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle
        self._closed = False

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        tokenizer_file: str = "tokenizer.json",
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_length: int = 0,
        lib_path: Optional[PathLike] = None,
    ) -> Reranker:
        """Download a cross-encoder reranker from Hugging Face Hub and open a session."""
        hf = load_from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            include_tokenizer=True,
            tokenizer_file=tokenizer_file,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
        )
        if hf["is_bundle"]:
            return cls.open(hf["model"], max_length=max_length, lib_path=lib_path)
        if "tokenizer" not in hf:
            raise HubError("repository does not contain tokenizer.json (required for Reranker)", repo_id)
        return cls.open(
            model=hf["model"],
            tokenizer=hf["tokenizer"],
            external=hf.get("external"),
            max_length=max_length,
            lib_path=lib_path,
        )

    @classmethod
    def open(
        cls,
        source: Optional[BytesOrPath] = None,
        *,
        model: Optional[BytesOrPath] = None,
        tokenizer: Optional[BytesOrPath] = None,
        external: Optional[ExternalWeights] = None,
        max_length: int = 0,
        lib_path: Optional[PathLike] = None,
    ) -> Reranker:
        """Open a reranker session from a `.bonnx` bundle or separate model/tokenizer inputs."""
        _validate_open_args(source, model, tokenizer, external)
        lib = _load_lib(lib_path)
        if source is not None:
            data = _read_bytes(source)
            h = int(lib.bonnx_reranker_open_bundle(data, len(data), max_length))
        elif external is not None:
            assert model is not None and tokenizer is not None
            mb = _read_bytes(model)
            tb = _read_bytes(tokenizer)
            nb = external[0].encode("utf-8")
            eb = _read_bytes(external[1])
            h = int(lib.bonnx_reranker_open_external(mb, len(mb), nb, len(nb), eb, len(eb), tb, len(tb), max_length))
        else:
            assert model is not None and tokenizer is not None
            mb = _read_bytes(model)
            tb = _read_bytes(tokenizer)
            h = int(lib.bonnx_reranker_open(mb, len(mb), tb, len(tb), max_length))
        if h == 0:
            raise BonnxError(-3, "Reranker.open")
        return cls(lib, h)

    def score(self, query: str, doc: str) -> float:
        """Score a single `(query, doc)` pair.

        Raises:
            BonnxError: With code `-8` if closed, or negative ABI code on failure.
        """
        return self.score_batch(query, [doc])[0]

    def score_batch(self, query: str, docs: Sequence[str]) -> List[float]:
        """Score multiple candidate documents against `query` in one ABI call.

        Returns:
            List of float relevance scores aligned with `docs`.

        Raises:
            BonnxError: With code `-8` if closed, or negative ABI code on failure.
        """
        if self._closed:
            raise BonnxError(-8, "reranker is closed")
        if not docs:
            return []
        qb = query.encode("utf-8")
        blob, lengths = _pack_texts(docs)
        out = (ctypes.c_float * len(docs))()
        rc = int(self._lib.bonnx_reranker_score_batch_f32(self._handle, qb, len(qb), blob, len(blob), lengths, len(docs), out, len(docs)))
        if rc < 0:
            raise BonnxError(rc, "score_batch")
        return [float(out[i]) for i in range(rc)]

    def close(self) -> None:
        """Release the underlying reranker handle. Safe to call multiple times."""
        if not self._closed:
            self._closed = True
            self._lib.bonnx_reranker_free(self._handle)

    def __enter__(self) -> Reranker:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()



_DTYPE_CODES: Dict[str, int] = DTYPE_CODES
_CODE_TO_DTYPE: Dict[int, str] = {v: k for k, v in DTYPE_CODES.items()}
_ARRAY_TYPECODE: Dict[str, str] = {
    "f32": "f", "f64": "d", "complex64": "f", "complex128": "d",
    "i64": "q", "u64": "Q",
    "i32": "i", "u32": "I", "i16": "h", "u16": "H",
    "f16": "H", "bf16": "H", "i8": "b", "u8": "B", "bool": "B",
    "f8e4m3fn": "B", "f8e4m3fnuz": "B", "f8e5m2": "B", "f8e5m2fnuz": "B",
    "u4": "B", "i4": "b", "f4e2m1": "B", "f8e8m0": "B",
    "u2": "B", "i2": "b", "f6e2m3": "B", "f6e3m2": "B",
}
_STRUCT_FMT: Dict[str, str] = {
    "f32": "<f", "f64": "<d", "complex64": "<f", "complex128": "<d",
    "i64": "<q", "u64": "<Q",
    "i32": "<i", "u32": "<I", "i16": "<h", "u16": "<H",
    "f16": "<H", "bf16": "<H", "i8": "<b", "u8": "<B", "bool": "<B",
    "f8e4m3fn": "<B", "f8e4m3fnuz": "<B", "f8e5m2": "<B", "f8e5m2fnuz": "<B",
    "u4": "<B", "i4": "<b", "f4e2m1": "<B", "f8e8m0": "<B",
    "u2": "<B", "i2": "<b", "f6e2m3": "<B", "f6e3m2": "<B",
}
_BYTE_DTYPES: Final[Tuple[str, ...]] = (
    "u8", "bool", "f8e4m3fn", "f8e4m3fnuz", "f8e5m2", "f8e5m2fnuz",
    "u4", "f4e2m1", "f8e8m0", "u2", "f6e2m3", "f6e3m2",
)


class Tensor:
    """First-class dense row-major tensor passed to or returned from `Session.run`."""

    __slots__ = ("dtype", "shape", "data")
    dtype: str
    shape: Tuple[int, ...]
    data: Any

    def __init__(self, dtype: str, shape: Sequence[int], data: Any) -> None:
        if dtype not in DTYPE_CODES:
            raise ValueError(f"unsupported tensor dtype: {dtype!r}")
        self.dtype = dtype
        self.shape = tuple(int(d) for d in shape)
        self.data = data

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def tolist(self) -> List[Any]:
        if isinstance(self.data, array.array):
            if self.dtype == "bool":
                return [bool(x) for x in self.data]
            return self.data.tolist()
        if isinstance(self.data, (bytes, bytearray)):
            return [bool(x) for x in self.data] if self.dtype == "bool" else list(self.data)
        return list(self.data)

    def to_numpy(self) -> Any:
        """Convert to a NumPy ndarray (requires optional `numpy` package)."""
        import numpy as np  # type: ignore[import-not-found]
        np_map = {
            "f32": np.float32, "f64": np.float64, "i64": np.int64, "u64": np.uint64,
            "i32": np.int32, "u32": np.uint32, "i16": np.int16, "u16": np.uint16,
            "i8": np.int8, "u8": np.uint8, "bool": np.bool_, "f16": np.float16,
        }
        if self.dtype == "string":
            return np.array(self.tolist(), dtype=object).reshape(self.shape)
        if self.dtype in np_map:
            return np.asarray(self.data, dtype=np_map[self.dtype]).reshape(self.shape)
        return np.asarray(self.data).reshape(self.shape)

    @classmethod
    def f32(cls, data: Sequence[float], shape: Sequence[int]) -> Tensor:
        return cls("f32", shape, array.array("f", data))

    @classmethod
    def f64(cls, data: Sequence[float], shape: Sequence[int]) -> Tensor:
        return cls("f64", shape, array.array("d", data))

    @classmethod
    def i64(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("i64", shape, array.array("q", data))

    @classmethod
    def i32(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("i32", shape, array.array("i", data))

    @classmethod
    def f16(cls, data: Union[bytes, bytearray, Sequence[int]], shape: Sequence[int]) -> Tensor:
        """Create an IEEE FP16 tensor from raw uint16 code units or little-endian bytes."""
        return cls("f16", shape, data if isinstance(data, (bytes, bytearray)) else array.array("H", data))

    @classmethod
    def bf16(cls, data: Union[bytes, bytearray, Sequence[int]], shape: Sequence[int]) -> Tensor:
        """Create a bfloat16 tensor from raw uint16 code units or little-endian bytes."""
        return cls("bf16", shape, data if isinstance(data, (bytes, bytearray)) else array.array("H", data))

    @classmethod
    def i16(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("i16", shape, array.array("h", data))

    @classmethod
    def u16(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("u16", shape, array.array("H", data))

    @classmethod
    def u32(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("u32", shape, array.array("I", data))

    @classmethod
    def u64(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("u64", shape, array.array("Q", data))

    @classmethod
    def i8(cls, data: Sequence[int], shape: Sequence[int]) -> Tensor:
        return cls("i8", shape, array.array("b", data))

    @classmethod
    def u8(cls, data: Union[bytes, bytearray, Sequence[int]], shape: Sequence[int]) -> Tensor:
        return cls("u8", shape, data if isinstance(data, (bytes, bytearray)) else bytes(data))

    @classmethod
    def bool(cls, data: Sequence[bool], shape: Sequence[int]) -> Tensor:
        return cls("bool", shape, bytes(1 if v else 0 for v in data))

    @classmethod
    def string(cls, data: Sequence[str], shape: Sequence[int]) -> Tensor:
        return cls("string", shape, list(data))

    @classmethod
    def empty(cls, dtype: str, shape: Sequence[int]) -> Tensor:
        """Allocate a zero-initialized tensor for any supported ONNX dtype and shape."""
        if dtype not in DTYPE_CODES:
            raise ValueError(f"unsupported tensor dtype: {dtype!r}")
        dims: List[int] = []
        size = 1
        for d in shape:
            di = int(d)
            if di < 0:
                raise ValueError(f"Tensor.empty: invalid dimension {d!r}")
            dims.append(di)
            size *= di
        if dtype == "string":
            return cls(dtype, dims, [""] * size)
        if dtype in _BYTE_DTYPES:
            return cls(dtype, dims, bytes(size))
        elem_count = size * 2 if dtype in ("complex64", "complex128") else size
        tc = _ARRAY_TYPECODE[dtype]
        itemsize = array.array(tc).itemsize
        arr = array.array(tc)
        arr.frombytes(bytes(elem_count * itemsize))
        return cls(dtype, dims, arr)

    @classmethod
    def from_numpy(cls, arr: Any) -> Tensor:
        """Create a Tensor from a NumPy ndarray (requires optional `numpy` package)."""
        import numpy as np  # type: ignore[import-not-found]
        a = np.ascontiguousarray(arr)
        np_map = {
            np.dtype("float32"): "f32", np.dtype("float64"): "f64",
            np.dtype("int64"): "i64", np.dtype("uint64"): "u64",
            np.dtype("int32"): "i32", np.dtype("uint32"): "u32",
            np.dtype("int16"): "i16", np.dtype("uint16"): "u16",
            np.dtype("int8"): "i8", np.dtype("uint8"): "u8",
            np.dtype("bool"): "bool", np.dtype("float16"): "f16",
            np.dtype("complex64"): "complex64", np.dtype("complex128"): "complex128",
        }
        if a.dtype in np_map:
            dt = np_map[a.dtype]
            if dt in _BYTE_DTYPES:
                return cls(dt, a.shape, a.tobytes())
            if dt == "f16":
                return cls("f16", a.shape, a.tobytes())
            out = array.array(_ARRAY_TYPECODE[dt])
            out.frombytes(a.tobytes())
            return cls(dt, a.shape, out)
        if a.dtype.kind in ("U", "S", "O"):
            return cls("string", a.shape, [str(x) for x in a.ravel().tolist()])
        raise TypeError(f"unsupported NumPy dtype: {a.dtype!r}")

    def __repr__(self) -> str:
        return f"Tensor(dtype={self.dtype!r}, shape={self.shape!r}, size={self.size})"


TensorInput = Union[Tensor, Tuple[str, Sequence[int], Sequence[Any]]]


def _normalize_external_weights(external: Optional[ExternalWeightsInput]) -> List[Tuple[str, bytes]]:
    if external is None:
        return []
    if isinstance(external, Mapping):
        return [(str(k), _read_bytes(v)) for k, v in external.items()]
    if isinstance(external, tuple) and len(external) == 2 and isinstance(external[0], str):
        return [(external[0], _read_bytes(external[1]))]
    return [(str(name), _read_bytes(blob)) for name, blob in external]


def encode_external_pack(external: ExternalWeightsInput) -> bytes:
    """Encode one or more external `.onnx_data` shards into the ABI pack format."""
    items = _normalize_external_weights(external)
    buf = bytearray(struct.pack("<I", len(items)))
    for name, raw in items:
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
        buf += struct.pack("<Q", len(raw))
        buf += raw
    return bytes(buf)


def encode_name_list(names: Optional[Sequence[str]]) -> bytes:
    """Encode a list of UTF-8 output names into the `bonnx_session_run_outputs` wire format."""
    if not names:
        return b""
    buf = bytearray(struct.pack("<I", len(names)))
    for name in names:
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
    return bytes(buf)


def _normalize_tensor_info(raw: Mapping[str, Any]) -> TensorInfo:
    raw_dtype = raw.get("dtype")
    raw_code = int(raw.get("onnx_dtype", raw_dtype if isinstance(raw_dtype, int) else 0))
    dtype_str = raw_dtype if isinstance(raw_dtype, str) else _CODE_TO_DTYPE.get(raw_code, "unknown")
    info: TensorInfo = {
        "name": str(raw.get("name", "")),
        "dtype": dtype_str,
        "onnx_dtype": raw_code,
        "shape": [int(d) for d in raw.get("shape", [])],
    }
    if isinstance(raw.get("kind"), str):
        info["kind"] = str(raw["kind"])
    if isinstance(raw.get("dim_params"), list):
        info["dim_params"] = [str(p) for p in raw["dim_params"]]
    if isinstance(raw.get("unknown_rank"), bool):
        info["unknown_rank"] = bool(raw["unknown_rank"])
    if isinstance(raw.get("doc_string"), str) and raw["doc_string"]:
        info["doc_string"] = str(raw["doc_string"])
    return info


def _normalize_model_metadata(raw: Mapping[str, Any]) -> ModelMetadata:
    opsets: List[OpsetInfo] = []
    for o in raw.get("opsets", []) or []:
        if isinstance(o, Mapping):
            opsets.append({"domain": str(o.get("domain", "ai.onnx")), "version": int(o.get("version", 0))})
    metadata: Dict[str, str] = {}
    for entry in raw.get("metadata", []) or []:
        if isinstance(entry, Mapping):
            metadata[str(entry.get("key", ""))] = str(entry.get("value", ""))
    return {
        "ir_version": int(raw.get("ir_version", 0)),
        "producer_name": str(raw.get("producer_name", "")),
        "producer_version": str(raw.get("producer_version", "")),
        "domain": str(raw.get("domain", "")),
        "model_version": int(raw.get("model_version", 0)),
        "doc_string": str(raw.get("doc_string", "")),
        "graph_name": str(raw.get("graph_name", "")),
        "opsets": opsets,
        "metadata": metadata,
    }


def _encode_tensor_body(dtype: str, shape: Sequence[int], values: Any) -> bytes:
    buf = bytearray()
    buf += struct.pack("<iI", DTYPE_CODES[dtype], len(shape))
    for d in shape:
        buf += struct.pack("<Q", int(d))
    if dtype == "string":
        sb = bytearray()
        for s in values:
            raw_s = s.encode("utf-8") if isinstance(s, str) else bytes(s)
            sb += struct.pack("<I", len(raw_s))
            sb += raw_s
        raw = bytes(sb)
    elif isinstance(values, (bytes, bytearray)) and dtype in _BYTE_DTYPES:
        raw = bytes(values)
    elif isinstance(values, array.array) and values.typecode == _ARRAY_TYPECODE[dtype] and sys.byteorder == "little":
        raw = values.tobytes()
    elif sys.byteorder == "little" and dtype not in ("f16", "bf16"):
        arr = array.array(
            _ARRAY_TYPECODE[dtype],
            (float(v) for v in values) if dtype in ("f32", "f64", "complex64", "complex128") else (1 if v else 0 for v in values) if dtype == "bool" else (int(v) for v in values),
        )
        raw = arr.tobytes()
    else:
        pack_one = struct.Struct(_STRUCT_FMT[dtype]).pack
        raw = b"".join(pack_one(float(v) if dtype in ("f32", "f64", "complex64", "complex128") else int(v)) for v in values)
    buf += struct.pack("<Q", len(raw))
    buf += raw
    return bytes(buf)


def _decode_tensor_body(data: bytes, pos: int) -> Tuple[Tensor, int]:
    code, rank = struct.unpack_from("<iI", data, pos)
    pos += 8
    shape = [int(struct.unpack_from("<Q", data, pos + r * 8)[0]) for r in range(rank)]
    pos += rank * 8
    byte_len = struct.unpack_from("<Q", data, pos)[0]
    pos += 8
    raw = data[pos:pos + byte_len]
    pos += byte_len
    dtype = _CODE_TO_DTYPE[code]
    if dtype == "string":
        strs: List[str] = []
        sp = 0
        while sp < byte_len:
            sl = struct.unpack_from("<I", raw, sp)[0]
            sp += 4
            strs.append(raw[sp:sp + sl].decode("utf-8"))
            sp += sl
        return Tensor(dtype, shape, strs), pos
    if dtype in _BYTE_DTYPES:
        return Tensor(dtype, shape, raw), pos
    if sys.byteorder == "little":
        arr = array.array(_ARRAY_TYPECODE[dtype])
        arr.frombytes(raw)
        return Tensor(dtype, shape, arr), pos
    st = struct.Struct(_STRUCT_FMT[dtype])
    return Tensor(dtype, shape, [x[0] for x in st.iter_unpack(raw)]), pos


def encode_tensor_pack(tensors: Mapping[str, TensorInput]) -> bytes:
    """Encode `{name: Tensor | (dtype, shape, values)}` into the binary tensor-pack wire format."""
    buf = bytearray()
    buf += struct.pack("<I", len(tensors))
    for name, item in tensors.items():
        if isinstance(item, Tensor):
            dtype, shape, values = item.dtype, item.shape, item.data
        else:
            dtype, shape, values = item
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
        buf += _encode_tensor_body(dtype, shape, values)
    return bytes(buf)


def decode_tensor_pack(data: bytes) -> Dict[str, Tensor]:
    """Decode a binary tensor-pack buffer into `{name: Tensor}`."""
    count = struct.unpack_from("<I", data, 0)[0]
    pos = 4
    out: Dict[str, Tensor] = {}
    for _ in range(count):
        name_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        name = data[pos:pos + name_len].decode("utf-8")
        pos += name_len
        t, pos = _decode_tensor_body(data, pos)
        out[name] = t
    return out


def _encode_value_record(buf: bytearray, val: Any) -> None:
    if isinstance(val, Tensor):
        buf.append(0)
        buf += _encode_tensor_body(val.dtype, val.shape, val.data)
    elif isinstance(val, tuple) and len(val) == 3 and isinstance(val[0], str):
        buf.append(0)
        buf += _encode_tensor_body(val[0], val[1], val[2])
    elif isinstance(val, list):
        buf.append(2)
        buf += struct.pack("<I", len(val))
        for item in val:
            _encode_value_record(buf, item)
    elif val is None:
        buf.append(3)
        buf.append(0)
    elif isinstance(val, Mapping) and "kind" in val:
        kind = val["kind"]
        if kind == "tensor":
            _encode_value_record(buf, val["value"])
        elif kind == "strings":
            shape = val["shape"]
            items = val["data"]
            buf.append(1)
            buf += struct.pack("<I", len(shape))
            for d in shape:
                buf += struct.pack("<Q", int(d))
            sb = bytearray()
            for item in items:
                raw_s = item.encode("utf-8") if isinstance(item, str) else bytes(item)
                sb += struct.pack("<I", len(raw_s))
                sb += raw_s
            buf += struct.pack("<Q", len(sb))
            buf += sb
        elif kind == "sequence":
            buf.append(2)
            items = val["items"]
            buf += struct.pack("<I", len(items))
            for item in items:
                _encode_value_record(buf, item)
        elif kind == "optional":
            buf.append(3)
            inner = val["value"]
            if inner is None:
                buf.append(0)
            else:
                buf.append(1)
                _encode_value_record(buf, inner)
        elif kind == "map":
            buf.append(4)
            entries = val["entries"]
            buf += struct.pack("<I", len(entries))
            for k, v in entries:
                _encode_value_record(buf, k)
                _encode_value_record(buf, v)
        else:
            raise ValueError(f"unknown value kind: {kind!r}")
    elif isinstance(val, Mapping):
        buf.append(4)
        buf += struct.pack("<I", len(val))
        for k, v in val.items():
            _encode_value_record(buf, k)
            _encode_value_record(buf, v)
    else:
        raise TypeError(f"unsupported ONNX value: {type(val).__name__}")


def _decode_value_record(data: bytes, pos: int, depth: int = 0) -> Tuple[Any, int]:
    if depth > 32:
        raise BonnxError(-5, "value pack nesting exceeds max depth")
    tag = data[pos]
    pos += 1
    if tag == 0:
        return _decode_tensor_body(data, pos)
    if tag == 1:
        rank = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        shape = [int(struct.unpack_from("<Q", data, pos + r * 8)[0]) for r in range(rank)]
        pos += rank * 8
        byte_len = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        end = pos + byte_len
        items: List[bytes] = []
        while pos < end:
            sl = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            items.append(data[pos:pos + sl])
            pos += sl
        return {"kind": "strings", "shape": shape, "data": items}, pos
    if tag == 2:
        count = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        out_seq: List[Any] = []
        for _ in range(count):
            item, pos = _decode_value_record(data, pos, depth + 1)
            out_seq.append(item)
        return {"kind": "sequence", "items": out_seq}, pos
    if tag == 3:
        present = data[pos]
        pos += 1
        if present == 0:
            return {"kind": "optional", "value": None}, pos
        inner, pos = _decode_value_record(data, pos, depth + 1)
        return {"kind": "optional", "value": inner}, pos
    if tag == 4:
        count = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        entries: List[Tuple[Any, Any]] = []
        for _ in range(count):
            k, pos = _decode_value_record(data, pos, depth + 1)
            v, pos = _decode_value_record(data, pos, depth + 1)
            entries.append((k, v))
        return {"kind": "map", "entries": entries}, pos
    raise BonnxError(-5, f"unknown value pack tag {tag}")


def encode_value_pack(values: Mapping[str, Any]) -> bytes:
    """Encode `{name: value}` (tensors, strings, sequences, optionals, maps) into `value_pack` format."""
    buf = bytearray(struct.pack("<I", len(values)))
    for name, val in values.items():
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
        _encode_value_record(buf, val)
    return bytes(buf)


def decode_value_pack(data: bytes) -> Dict[str, Any]:
    """Decode a recursive `value_pack` buffer returned by `bonnx_session_run_values`."""
    count = struct.unpack_from("<I", data, 0)[0]
    pos = 4
    out: Dict[str, Any] = {}
    for _ in range(count):
        name_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        name = data[pos:pos + name_len].decode("utf-8")
        pos += name_len
        v, pos = _decode_value_record(data, pos, 0)
        out[name] = v
    return out


class Session:
    """Generic session capable of running ANY supported ONNX model (context-manager safe)."""

    inputs: List[TensorInfo]
    outputs: List[TensorInfo]
    metadata: ModelMetadata

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle
        self._closed = False
        self.inputs = [_normalize_tensor_info(x) for x in self._read_meta(lib.bonnx_session_inputs_json, "inputs")]
        self.outputs = [_normalize_tensor_info(x) for x in self._read_meta(lib.bonnx_session_outputs_json, "outputs")]
        self.metadata = _normalize_model_metadata(self._read_meta_obj(lib.bonnx_session_metadata_json, "metadata"))

    def _read_meta_obj(self, fn: Callable[..., int], label: str) -> Dict[str, Any]:
        cap = 4096
        while True:
            buf = ctypes.create_string_buffer(cap)
            rc = int(fn(self._handle, buf, cap))
            if rc == -2 and cap < 4 * 1024 * 1024:
                cap *= 2
                continue
            if rc < 0:
                raise BonnxError(rc, label)
            return json.loads(buf.raw[:rc].decode("utf-8"))

    def _read_meta(self, fn: Callable[..., int], label: str) -> List[Dict[str, Any]]:
        return cast(List[Dict[str, Any]], self._read_meta_obj(fn, label))

    @property
    def input_names(self) -> List[str]:
        """Declared graph input names in model order."""
        return [info["name"] for info in self.inputs]

    @property
    def output_names(self) -> List[str]:
        """Declared graph output names in model order."""
        return [info["name"] for info in self.outputs]

    def input(self, name: str) -> Optional[TensorInfo]:
        """Look up a declared graph input by exact name."""
        for info in self.inputs:
            if info["name"] == name:
                return info
        return None

    def output(self, name: str) -> Optional[TensorInfo]:
        """Look up a declared graph output by exact name."""
        for info in self.outputs:
            if info["name"] == name:
                return info
        return None

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        options: Optional[SessionOptions] = None,
        lib_path: Optional[PathLike] = None,
    ) -> Session:
        """Download any ONNX or `.bonnx` model from Hugging Face Hub and open a generic session."""
        hf = load_from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            include_tokenizer=False,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
        )
        return cls.open(hf["model"], external=hf.get("external"), options=options, lib_path=lib_path)

    @classmethod
    def open(
        cls,
        source: BytesOrPath,
        *,
        external: Optional[ExternalWeightsInput] = None,
        options: Optional[SessionOptions] = None,
        lib_path: Optional[PathLike] = None,
    ) -> Session:
        """Open any `.onnx` / `.onnx.gz` / `.onnx.zst` / `.bonnx` model."""
        lib = _load_lib(lib_path)
        data = _read_bytes(source)
        blobs = _normalize_external_weights(external)
        if len(blobs) > 1:
            pack = encode_external_pack(blobs)
            h = int(lib.bonnx_session_open_external_pack(data, len(data), pack, len(pack)))
        elif len(blobs) == 1:
            nb = blobs[0][0].encode("utf-8")
            eb = blobs[0][1]
            h = int(lib.bonnx_session_open_external(data, len(data), nb, len(nb), eb, len(eb)))
        elif data[:4] == b"BONX":
            h = int(lib.bonnx_session_open_bundle(data, len(data)))
        else:
            h = int(lib.bonnx_session_open(data, len(data)))
        if h == 0:
            raise BonnxError(-3, "Session.open")
        if options is not None:
            cfg = json.dumps({"parallel": options.execution_mode == "parallel"}).encode("utf-8")
            rc = int(lib.bonnx_session_set_options(h, cfg, len(cfg)))
            if rc < 0:
                lib.bonnx_session_free(h)
                raise BonnxError(rc, "Session.open(set_options)")
        return cls(lib, h)

    def run(
        self,
        inputs: Mapping[str, TensorInput],
        outputs: Optional[Sequence[str]] = None,
    ) -> Dict[str, Tensor]:
        """Run the model on arbitrary named dense tensors and return requested (or all) outputs."""
        if self._closed:
            raise BonnxError(-8, "session is closed")
        req = encode_tensor_pack(inputs)
        if outputs:
            name_bytes = encode_name_list(outputs)
            out_len = int(self._lib.bonnx_session_run_outputs(self._handle, req, len(req), name_bytes, len(name_bytes)))
        else:
            out_len = int(self._lib.bonnx_session_run(self._handle, req, len(req)))
        if out_len < 0:
            raise BonnxError(out_len, "run")
        buf = ctypes.create_string_buffer(max(1, out_len))
        rc = int(self._lib.bonnx_session_read_output(self._handle, buf, out_len))
        if rc < 0:
            raise BonnxError(rc, "read_output")
        return decode_tensor_pack(buf.raw[:rc])

    def run_values(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        """Run the model on tagged ONNX values (tensors, strings, sequences, optionals, maps)."""
        if self._closed:
            raise BonnxError(-8, "session is closed")
        req = encode_value_pack(inputs)
        out_len = int(self._lib.bonnx_session_run_values(self._handle, req, len(req)))
        if out_len < 0:
            raise BonnxError(out_len, "run_values")
        buf = ctypes.create_string_buffer(max(1, out_len))
        rc = int(self._lib.bonnx_session_read_output(self._handle, buf, out_len))
        if rc < 0:
            raise BonnxError(rc, "read_output")
        return decode_value_pack(buf.raw[:rc])

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lib.bonnx_session_free(self._handle)

    def __enter__(self) -> Session:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()


class Runtime:
    """Reusable runtime configuration holder so callers omit `lib_path` and `options` on each call.

    Example:
        ```python
        rt = bonnx.Runtime(options=bonnx.SessionOptions(execution_mode="parallel"))
        with rt.open_session("model.onnx") as sess:
            out = sess.run({"x": bonnx.Tensor.f32([1.0, 2.0], [1, 2])})
        ```
    """

    lib_path: Optional[PathLike]
    options: Optional[SessionOptions]

    def __init__(
        self,
        lib_path: Optional[PathLike] = None,
        *,
        options: Optional[SessionOptions] = None,
    ) -> None:
        self.lib_path = lib_path
        self.options = options

    def version(self) -> int:
        return version(lib_path=self.lib_path)

    def op_count(self) -> int:
        return op_count(lib_path=self.lib_path)

    def inspect(self, model: BytesOrPath) -> ModelInspectInfo:
        return inspect(model, lib_path=self.lib_path)

    def check(self, model: BytesOrPath) -> ModelCheckResult:
        return check(model, lib_path=self.lib_path)

    def meta(self, bundle: BytesOrPath) -> BundleMeta:
        return meta(bundle, lib_path=self.lib_path)

    def tokenize(self, tokenizer: BytesOrPath, text: str, max_length: int = 0) -> List[int]:
        return tokenize(tokenizer, text, max_length=max_length, lib_path=self.lib_path)

    def decode(self, tokenizer: BytesOrPath, ids: Sequence[int], *, skip_special: bool = True) -> str:
        return decode(tokenizer, ids, skip_special=skip_special, lib_path=self.lib_path)

    def top_k(self, query: Sequence[float], corpus: Sequence[float], dim: int, k: int) -> List[TopKHit]:
        return top_k(query, corpus, dim, k, lib_path=self.lib_path)

    def open_session(
        self,
        source: BytesOrPath,
        *,
        external: Optional[ExternalWeightsInput] = None,
        options: Optional[SessionOptions] = None,
    ) -> Session:
        return Session.open(
            source,
            external=external,
            options=options if options is not None else self.options,
            lib_path=self.lib_path,
        )

    def open_session_from_hub(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        options: Optional[SessionOptions] = None,
    ) -> Session:
        return Session.from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
            options=options if options is not None else self.options,
            lib_path=self.lib_path,
        )

    def open_embedder(
        self,
        source: Optional[BytesOrPath] = None,
        *,
        model: Optional[BytesOrPath] = None,
        tokenizer: Optional[BytesOrPath] = None,
        external: Optional[ExternalWeights] = None,
        max_length: int = 0,
    ) -> Embedder:
        return Embedder.open(
            source,
            model=model,
            tokenizer=tokenizer,
            external=external,
            max_length=max_length,
            lib_path=self.lib_path,
        )

    def open_embedder_from_hub(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        tokenizer_file: str = "tokenizer.json",
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_length: int = 0,
    ) -> Embedder:
        return Embedder.from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            tokenizer_file=tokenizer_file,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
            max_length=max_length,
            lib_path=self.lib_path,
        )

    def open_reranker(
        self,
        source: Optional[BytesOrPath] = None,
        *,
        model: Optional[BytesOrPath] = None,
        tokenizer: Optional[BytesOrPath] = None,
        external: Optional[ExternalWeights] = None,
        max_length: int = 0,
    ) -> Reranker:
        return Reranker.open(
            source,
            model=model,
            tokenizer=tokenizer,
            external=external,
            max_length=max_length,
            lib_path=self.lib_path,
        )

    def open_reranker_from_hub(
        self,
        repo_id: str,
        *,
        revision: str = "main",
        dtype: HubDType = "auto",
        model_file: Optional[str] = None,
        subfolder: Optional[str] = None,
        prefer_bundle: bool = True,
        tokenizer_file: str = "tokenizer.json",
        token: Optional[str] = None,
        endpoint: Optional[str] = None,
        cache_dir: Optional[PathLike] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_length: int = 0,
    ) -> Reranker:
        return Reranker.from_hub(
            repo_id,
            revision=revision,
            dtype=dtype,
            model_file=model_file,
            subfolder=subfolder,
            prefer_bundle=prefer_bundle,
            tokenizer_file=tokenizer_file,
            token=token,
            endpoint=endpoint,
            cache_dir=cache_dir,
            headers=headers,
            max_length=max_length,
            lib_path=self.lib_path,
        )


# ---------------------------------------------------------------------------
# Zero-dependency Hugging Face Hub loader (stdlib urllib only)
# ---------------------------------------------------------------------------

DEFAULT_HF_ENDPOINT: Final[str] = "https://huggingface.co"

HubDType = Literal["auto", "q8", "int8", "uint8", "q4", "q4f16", "bnb4", "fp16", "fp32"]


class _HubModelRequired(TypedDict):
    repo_id: str
    revision: str
    is_bundle: bool
    model: bytes
    files: Dict[str, str]
    cache_hit: bool


class HubModel(_HubModelRequired, total=False):
    """Files downloaded and resolved from a Hugging Face model repository."""

    tokenizer: bytes
    external: Tuple[str, bytes]


class HubError(RuntimeError):
    """Raised when resolving or downloading a model from Hugging Face Hub fails."""

    repo_id: str
    status: Optional[int]

    def __init__(self, message: str, repo_id: str, status: Optional[int] = None) -> None:
        super().__init__(f"bonnx hub ({repo_id}): {message}")
        self.repo_id = repo_id
        self.status = status


_HUB_DTYPE_CANDIDATES: Final[Dict[str, Tuple[str, ...]]] = {
    "auto": (
        "model_quantized.onnx",
        "model_int8.onnx",
        "model_uint8.onnx",
        "model_q4f16.onnx",
        "model_q4.onnx",
        "model_fp16.onnx",
        "model.onnx",
    ),
    "q8": ("model_quantized.onnx", "model_int8.onnx", "model_uint8.onnx"),
    "int8": ("model_int8.onnx", "model_quantized.onnx"),
    "uint8": ("model_uint8.onnx", "model_quantized.onnx"),
    "q4": ("model_q4.onnx", "model_q4f16.onnx"),
    "q4f16": ("model_q4f16.onnx", "model_q4.onnx"),
    "bnb4": ("model_bnb4.onnx",),
    "fp16": ("model_fp16.onnx",),
    "fp32": ("model.onnx",),
}


def _hub_endpoint(endpoint: Optional[str]) -> str:
    return (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")


def _hub_headers(token: Optional[str], headers: Optional[Mapping[str, str]]) -> Dict[str, str]:
    out = dict(headers) if headers else {}
    tok = token or os.environ.get("HF_TOKEN")
    if tok and not any(k.lower() == "authorization" for k in out):
        out["Authorization"] = f"Bearer {tok}"
    return out


def _hub_cache_dir(cache_dir: Optional[PathLike]) -> pathlib.Path:
    if cache_dir is not None:
        return pathlib.Path(cache_dir)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return pathlib.Path(hf_home) / "bonnx"
    return pathlib.Path.home() / ".cache" / "bonnx" / "hub"


def _encode_repo_path(path: str) -> str:
    return "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))


def list_hub_files(
    repo_id: str,
    *,
    revision: str = "main",
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Tuple[str, List[str]]:
    """Query the Hugging Face Hub API and return `(resolved_sha, repo_files)`."""
    base = _hub_endpoint(endpoint)
    url = f"{base}/api/models/{_encode_repo_path(repo_id)}/revision/{urllib.parse.quote(revision, safe='')}"
    req = urllib.request.Request(url, headers=_hub_headers(token, headers))
    try:
        with urllib.request.urlopen(req) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HubError(f"failed to list repository files (HTTP {exc.code})", repo_id, exc.code) from exc
    except urllib.error.URLError as exc:
        raise HubError(f"network error listing repository files: {exc.reason}", repo_id) from exc
    sha = payload.get("sha") or revision
    siblings = payload.get("siblings") or []
    files = [s["rfilename"] for s in siblings if isinstance(s, dict) and isinstance(s.get("rfilename"), str)]
    return str(sha), files


def select_onnx_file(
    repo_files: Sequence[str],
    *,
    model_file: Optional[str] = None,
    dtype: HubDType = "auto",
    subfolder: Optional[str] = None,
    prefer_bundle: bool = True,
) -> Tuple[str, bool]:
    """Select the best `.onnx` or `.bonnx` file path from a repository listing."""
    file_set = set(repo_files)
    if model_file is not None:
        if repo_files and model_file not in file_set:
            raise HubError(f"requested file '{model_file}' not found in repository", "select")
        return model_file, model_file.endswith(".bonnx")
    if prefer_bundle:
        for f in repo_files:
            if f.endswith(".bonnx"):
                return f, True
    names = _HUB_DTYPE_CANDIDATES.get(dtype, _HUB_DTYPE_CANDIDATES["auto"])
    prefixes = (subfolder.strip("/") + "/",) if subfolder else ("onnx/", "")
    for prefix in prefixes:
        for name in names:
            candidate = prefix + name
            if candidate in file_set:
                return candidate, False
    for prefix in prefixes:
        for f in repo_files:
            if f.startswith(prefix) and f.endswith(".onnx"):
                return f, False
    for f in repo_files:
        if f.endswith(".onnx"):
            return f, False
    raise HubError(f"no matching .onnx or .bonnx file found (dtype='{dtype}')", "select")


def _fetch_hub_file(
    repo_id: str,
    revision: str,
    file_path: str,
    *,
    token: Optional[str],
    endpoint: Optional[str],
    cache_root: pathlib.Path,
    headers: Optional[Mapping[str, str]],
) -> Tuple[bytes, bool]:
    base = _hub_endpoint(endpoint)
    url = f"{base}/{_encode_repo_path(repo_id)}/resolve/{urllib.parse.quote(revision, safe='')}/{_encode_repo_path(file_path)}"
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
    cache_path = cache_root / f"{key}.bin"
    if cache_path.is_file():
        return cache_path.read_bytes(), True
    req = urllib.request.Request(url, headers=_hub_headers(token, headers))
    try:
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        raise HubError(f"failed to download '{file_path}' (HTTP {exc.code})", repo_id, exc.code) from exc
    except urllib.error.URLError as exc:
        raise HubError(f"network error downloading '{file_path}': {exc.reason}", repo_id) from exc
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, cache_path)
    return data, False


def load_from_hub(
    repo_id: str,
    *,
    revision: str = "main",
    dtype: HubDType = "auto",
    model_file: Optional[str] = None,
    subfolder: Optional[str] = None,
    prefer_bundle: bool = True,
    include_tokenizer: bool = True,
    tokenizer_file: str = "tokenizer.json",
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
    cache_dir: Optional[PathLike] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> HubModel:
    """Resolve and download an ONNX or `.bonnx` model (plus optional tokenizer/external weights) from Hugging Face Hub."""
    if not repo_id or "/" not in repo_id:
        raise HubError(f"expected 'owner/repo' identifier, got '{repo_id}'", repo_id)
    sha, files = list_hub_files(repo_id, revision=revision, token=token, endpoint=endpoint, headers=headers)
    file_set = set(files)
    selected_path, is_bundle = select_onnx_file(
        files,
        model_file=model_file,
        dtype=dtype,
        subfolder=subfolder,
        prefer_bundle=prefer_bundle,
    )
    cache_root = _hub_cache_dir(cache_dir)
    model_bytes, all_cached = _fetch_hub_file(
        repo_id, sha, selected_path, token=token, endpoint=endpoint, cache_root=cache_root, headers=headers
    )
    resolved_files: Dict[str, str] = {"model": selected_path}
    result: HubModel = {
        "repo_id": repo_id,
        "revision": sha,
        "is_bundle": is_bundle,
        "model": model_bytes,
        "files": resolved_files,
        "cache_hit": all_cached,
    }
    if not is_bundle:
        exact_ext = selected_path + "_data"
        parent = selected_path.rsplit("/", 1)[0] if "/" in selected_path else ""
        generic_ext = f"{parent}/model.onnx_data" if parent else "model.onnx_data"
        ext_path: Optional[str] = None
        if exact_ext in file_set:
            ext_path = exact_ext
        elif selected_path.endswith("model.onnx") and generic_ext in file_set:
            ext_path = generic_ext
        if ext_path is not None:
            ext_bytes, ext_cached = _fetch_hub_file(
                repo_id, sha, ext_path, token=token, endpoint=endpoint, cache_root=cache_root, headers=headers
            )
            result["external"] = (ext_path.rsplit("/", 1)[-1], ext_bytes)
            resolved_files["external"] = ext_path
            all_cached = all_cached and ext_cached
        if include_tokenizer and tokenizer_file in file_set:
            tok_bytes, tok_cached = _fetch_hub_file(
                repo_id, sha, tokenizer_file, token=token, endpoint=endpoint, cache_root=cache_root, headers=headers
            )
            result["tokenizer"] = tok_bytes
            resolved_files["tokenizer"] = tokenizer_file
            all_cached = all_cached and tok_cached
    result["cache_hit"] = all_cached
    return result
