"""
Files by their paths: local ones, and those at a URL.

A URL names a place that Arrow has a filesystem for, such as
``abfss://container@account.dfs.core.windows.net/orders`` or
``s3://bucket/orders``. A scan of a folder or a glob pattern reads the same files
in the same order in either place. Local files are opened as they always were;
a file at a URL is read with few large requests, several at a time.

Arrow finds the credentials itself (for Azure: a workload or managed identity,
the environment, or the Azure CLI). ``AZURE_STORAGE_KEY``, which the Azure CLI
reads too, gives an account key instead.
"""

from __future__ import annotations

from contextlib import suppress
from fnmatch import fnmatchcase
import glob
import io
import os
from pathlib import Path
import shutil
import threading
import time
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    cast,
)
from urllib.parse import (
    SplitResult,
    parse_qsl,
    quote,
    unquote,
    urlsplit,
)

import pyarrow as pa

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )

    import pyarrow.fs as pafs

    from pandas.lazy.threads import LazyPool

# What one request asks for. A store sends each at 50 to 200 MB/s, so a longer
# range is read in several at a time.
_REQUEST_BYTES = 1 << 23
REQUESTS_AT_ONCE = 32
# ... for a few bytes of each file, which is waiting and nothing else
SMALL_REQUESTS_AT_ONCE = 128
# ... and for each thread of the engine, so that those that wait for a store keep up
# with it
_REQUESTS_A_THREAD = 8
# Read ahead by a reader of lines
_LINES_BYTES = 1 << 16
# Of more files than this in a folder, the folder is listed: one request for thousands
_ASKED_ONE_BY_ONE = 4
# How long (in seconds) it is taken as known when a file at a URL last changed: a
# query asks several times
_KNOWN_FOR = 2.0

_lock = threading.Lock()
# by scheme, host and options of the URL: the filesystem, and what its paths have
# before the path of the URL
_filesystems: dict[tuple[str, str, str], tuple[pafs.FileSystem, str]] = {}
_infos: dict[str, tuple[float, pafs.FileInfo]] = {}
_listed: dict[str, tuple[float, list[str]]] = {}


def is_url(path: str) -> bool:
    return "://" in path


def filesystem_of(url: str) -> tuple[pafs.FileSystem, str]:
    """The filesystem of ``url``, one for all URLs of a store, and the path in it."""
    parts = urlsplit(url, allow_fragments=False)
    path = unquote(parts.path).rstrip("/")
    if parts.scheme == "file" and path[2:3] == ":":  # (/C:/folder of Windows)
        path = path[1:]
    key = (parts.scheme, parts.netloc, parts.query)
    with _lock:
        found = _filesystems.get(key)
    if found is None:
        found = _connected(url, parts, path)
        with _lock:
            found = _filesystems.setdefault(key, found)
    filesystem, before = found
    return filesystem, before + path


def _connected(url: str, parts: SplitResult, path: str) -> tuple[pafs.FileSystem, str]:
    import pyarrow.fs as pafs

    filesystem, inside = pafs.FileSystem.from_uri(url)
    # (Arrow's own reads of a file at a URL take these threads, 8 by default,
    # which wait for the store most of the time)
    if parts.scheme != "file" and pa.io_thread_count() < REQUESTS_AT_ONCE:
        pa.set_io_thread_count(REQUESTS_AT_ONCE)
    account_key = os.environ.get("AZURE_STORAGE_KEY")
    if account_key and parts.scheme in ("abfs", "abfss"):
        options = {
            name: value
            for name, value in parse_qsl(parts.query)
            if name in ("blob_storage_authority", "dfs_storage_authority")
        }
        scheme = "http" if "enable_tls=false" in parts.query else "https"
        filesystem = pafs.AzureFileSystem(
            (parts.hostname or "").split(".")[0],
            account_key=account_key,
            blob_storage_scheme=scheme,
            dfs_storage_scheme=scheme,
            **options,
        )
    return filesystem, inside.rstrip("/").removesuffix(path)


def is_pattern(path: str) -> bool:
    """Whether a local ``path`` is a pattern of ``glob`` (``*``, ``?``, ``[ab]``) and
    not a file or folder of that very name."""
    return glob.has_magic(path) and not os.path.exists(path)


def files_at(path: str) -> list[str]:
    """The files of a scan of ``path``, in the order it reads them: those that a
    pattern matches, and at a URL those of a folder. A local folder stays as it is,
    for Arrow to list."""
    if is_url(path):
        return _files_at_url(path)
    if not is_pattern(path):
        return [path]
    files = sorted(glob.glob(path))
    if not files:
        raise FileNotFoundError(f"No files found matching pattern: {path}")
    return files


def csv_files_at(path: str) -> list[str]:
    """``files_at`` for CSV files, which Arrow does not list."""
    if is_url(path) or is_pattern(path) or not os.path.isdir(path):
        return files_at(path)
    if files := files_in(path):
        return files
    raise FileNotFoundError(f"No files found at {path}")


def _files_at_url(url: str) -> list[str]:
    now = time.monotonic()
    with _lock:
        at, files = _listed.get(url, (0.0, []))
        for old in [u for u, (then, _) in _listed.items() if now - then > _KNOWN_FOR]:
            del _listed[old]
    if not files or now - at > _KNOWN_FOR:
        files = _list_url(url)
        with _lock:
            _listed[url] = now, files
    return files


def _list_url(url: str) -> list[str]:
    parts = urlsplit(url, allow_fragments=False)
    names = parts.path.rstrip("/").split("/")
    first = next((i for i, name in enumerate(names) if "*" in name), len(names))
    # places with their paths in the URL, one name of the pattern after the other
    found = ["/".join(names[:first])]
    for i in range(first, len(names)):
        last = i == len(names) - 1
        found = [
            f"{folder}/{quote(name)}"
            for folder in found
            for name, is_file_ in _listing(parts._replace(path=folder).geturl())
            if is_file_ == last and _matches(name, unquote(names[i]))
        ]
    files = [parts._replace(path=path).geturl() for path in found]
    if first == len(names) and not is_file(files[0]):
        # those that Arrow takes for its own, or another program's, are left out
        files = [
            parts._replace(path=f"{found[0]}/{quote(name)}").geturl()
            for name, is_file_ in _listing(files[0], recursive=True)
            if is_file_ and not any(p.startswith(("_", ".")) for p in name.split("/"))
        ]
    if not files:
        raise FileNotFoundError(f"No files found at {url}")
    return sorted(files)


def _listing(folder: str, recursive: bool = False) -> list[tuple[str, bool]]:
    """What is in the folder at a URL: the paths from there, and whether each is a
    file."""
    import pyarrow.fs as pafs

    filesystem, inside = filesystem_of(folder)
    selector = pafs.FileSelector(inside, recursive=recursive, allow_not_found=True)
    now = time.monotonic()
    parts = urlsplit(folder, allow_fragments=False)
    found = []
    for info in filesystem.get_file_info(selector):
        name = info.path.removeprefix(inside).lstrip("/")
        found.append((name, bool(info.is_file)))
        if info.is_file:
            url = parts._replace(path=f"{parts.path}/{quote(name)}").geturl()
            with _lock:
                _infos[url] = now, info
    return found


def _matches(name: str, pattern: str) -> bool:
    """As ``glob`` finds names."""
    return fnmatchcase(name, pattern) and (
        pattern.startswith(".") or not name.startswith(".")
    )


def _info(urls: Sequence[str]) -> list[pafs.FileInfo]:
    """What the stores say of the files, asked at most every ``_KNOWN_FOR`` seconds."""
    now = time.monotonic()
    with _lock:
        for url in [u for u, (at, _) in _infos.items() if now - at > _KNOWN_FOR]:
            del _infos[url]
        found = {url: _infos[url][1] for url in urls if url in _infos}
    missing = [url for url in dict.fromkeys(urls) if url not in found]
    in_folders: dict[str, list[str]] = {}
    for url in missing if len(missing) > _ASKED_ONE_BY_ONE else []:
        parts = urlsplit(url, allow_fragments=False)
        folder = parts._replace(path=parts.path.rpartition("/")[0]).geturl()
        in_folders.setdefault(folder, []).append(url)
    for folder, inside in in_folders.items():
        if len(inside) > _ASKED_ONE_BY_ONE:
            _listing(folder)
            with _lock:
                found.update((u, _infos[u][1]) for u in inside if u in _infos)
    for url in missing:
        if url not in found:
            filesystem, path = filesystem_of(url)
            found[url] = info = filesystem.get_file_info(path)
            with _lock:
                _infos[url] = now, info
    return [found[url] for url in urls]


def is_file(path: str) -> bool:
    if not is_url(path):
        return os.path.isfile(path)
    return bool(_info([path])[0].is_file)


def file_size(path: str) -> int:
    if not is_url(path):
        return os.path.getsize(path)
    size = _info([path])[0].size
    if size is None:
        raise FileNotFoundError(path)
    return int(size)


def changed_at(urls: Sequence[str]) -> list[tuple[int, int]] | None:
    """When files at URLs were last changed (in nanoseconds), and their sizes. None
    if a store does not tell."""
    try:
        infos = _info(urls)
    except OSError:
        # (whoever reads the files says why)
        return None
    if not all(info.is_file and info.mtime_ns and info.size for info in infos):
        return None
    return [(info.mtime_ns, info.size) for info in infos]


def open_lines(path: str) -> BinaryIO:
    """The file ``path`` for reading a few lines at some places of it."""
    if not is_url(path):
        return open(path, "rb")
    filesystem, inside = filesystem_of(path)
    file = cast("io.RawIOBase", filesystem.open_input_file(inside))
    return io.BufferedReader(file, _LINES_BYTES)


def on_each[T, U](work: Callable[[T], U], of: Sequence[T], at_url: bool) -> list[U]:
    """``work`` on each of ``of``, which mostly waits for a store if ``at_url``: then
    many side by side."""
    from pandas.lazy.threads import shared_pool

    if len(of) < 2 or not at_url:
        return list(map(work, of))
    # (it may itself use the threads that send requests)
    return list(shared_pool("lazy-files", workers=SMALL_REQUESTS_AT_ONCE).map(work, of))


def starts_of(paths: Sequence[str], n_bytes: int) -> list[bytes]:
    """The first ``n_bytes`` of each file."""

    def start(path: str) -> bytes:
        with open_lines(path) as file:
            return file.read(n_bytes)

    return on_each(start, paths, bool(paths) and is_url(paths[0]))


def arrow_input(path: str) -> str | pa.NativeFile:
    """What Arrow's CSV readers take to read the whole file ``path``."""
    if not is_url(path):
        return path
    filesystem, inside = filesystem_of(path)
    return filesystem.open_input_stream(inside, buffer_size=_REQUEST_BYTES)


def joined(folder: str, name: str) -> str:
    """The path of ``name`` (quoted, for a URL) in ``folder``."""
    if not is_url(folder):
        return os.path.join(folder, name)
    parts = urlsplit(folder, allow_fragments=False)
    return parts._replace(path=f"{parts.path.rstrip('/')}/{name}").geturl()


def name_of(path: str) -> str:
    """The name of a file, without its folder or the options of a URL."""
    if is_url(path):
        path = unquote(urlsplit(path, allow_fragments=False).path)
    return os.path.basename(path)


def look_again() -> None:
    """Forget what is known of the files at URLs: they changed, or may have."""
    with _lock:
        _listed.clear()
        _infos.clear()


def files_in(folder: str) -> list[str]:
    """What a scan of ``folder`` reads: nothing when there is no such folder."""
    if is_url(folder):
        look_again()
        try:
            return _files_at_url(folder)
        except FileNotFoundError:
            return []
    found = []
    for at, folders, names in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(("_", "."))]
        found += [os.path.join(at, n) for n in names if not n.startswith(("_", "."))]
    return sorted(found)


def make_folder(folder: str) -> None:
    if is_url(folder):
        # (a store without folders has nothing to do)
        filesystem, inside = filesystem_of(folder)
        filesystem.create_dir(inside, recursive=True)
    else:
        os.makedirs(folder, exist_ok=True)


def create(path: str) -> pa.NativeFile:
    """A new file, open to be written."""
    if is_url(path):
        filesystem, inside = filesystem_of(path)
        return filesystem.open_output_stream(inside, compression=None)
    return pa.OSFile(path, "wb")


def delete(path: str) -> None:
    """Delete a file, if there is one."""
    try:
        if is_url(path):
            filesystem, inside = filesystem_of(path)
            filesystem.delete_file(inside)
        else:
            Path(path).unlink()
    except FileNotFoundError:
        pass


def delete_folder(folder: str) -> None:
    """Delete a folder with all in it, if there is one."""
    if is_url(folder):
        filesystem, inside = filesystem_of(folder)
        filesystem.delete_dir_contents(inside, missing_dir_ok=True)
        with suppress(FileNotFoundError):
            filesystem.delete_dir(inside)
    else:
        shutil.rmtree(folder, ignore_errors=True)


def move(source: str, target: str) -> None:
    """Move a file to a place in the same store."""
    if not is_url(source):
        os.replace(source, target)
        return
    filesystem, before = filesystem_of(source)
    after = filesystem_of(target)[1]
    try:
        filesystem.move(before, after)
        return
    except (OSError, NotImplementedError):
        if not is_file(source):
            raise
    # Blob storage without a hierarchical namespace cannot rename. It copies
    # what is not too large for one request itself.
    try:
        filesystem.copy_file(before, after)
    except (OSError, NotImplementedError):
        with (
            filesystem.open_input_stream(before) as data,
            filesystem.open_output_stream(after) as out,
        ):
            while chunk := data.read(_REQUEST_BYTES):
                out.write(chunk)
    filesystem.delete_file(before)


def request_pool() -> LazyPool:
    """The threads that wait for stores, which takes no core."""
    from pandas.lazy.threads import (
        shared_pool,
        thread_count,
    )

    n = max(REQUESTS_AT_ONCE, _REQUESTS_A_THREAD * thread_count())
    return shared_pool("lazy-requests", workers=n)


def read_range(url: str, start: int, stop: int) -> pa.Buffer:
    """The bytes from ``start`` to ``stop`` of the file at ``url``."""
    filesystem, inside = filesystem_of(url)
    with filesystem.open_input_file(inside) as file:
        if stop - start <= _REQUEST_BYTES:
            return pa.py_buffer(file.read_at(stop - start, start))
        out = pa.allocate_buffer(stop - start)
        view = memoryview(out).cast("B")

        def read(at: int) -> None:
            data = file.read_at(min(_REQUEST_BYTES, stop - at), at)
            view[at - start : at - start + len(data)] = memoryview(data)

        pool = request_pool()
        for done in [
            pool.submit(read, at) for at in range(start, stop, _REQUEST_BYTES)
        ]:
            done.result()
        return out


def insides(urls: Iterable[str]) -> tuple[pafs.FileSystem, list[str]]:
    """The filesystem of files at URLs of one store, and their paths in it."""
    found = [filesystem_of(url) for url in urls]
    return found[0][0], [path for _, path in found]
