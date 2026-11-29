"""Extract named DTU members using byte ranges from the public ZIP archives."""

import argparse
import io
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import requests


ARCHIVES = {
    "processed": (
        "https://drive.usercontent.google.com/download"
        "?id=11NBPiVAnjB7HxMIE56rl_2Zk1it0IkWp&export=download&confirm=t"
    ),
    "points": "https://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip",
    "sample": "https://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip",
}


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        response = self.session.head(url, allow_redirects=True, timeout=(12, 20))
        response.raise_for_status()
        self.url = response.url
        self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.block_offset = -1
        self.block = b""
        self.block_size = 2 * 1024**2

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        if origin + offset < 0:
            raise ValueError("Negative ZIP offset")
        self.position = origin + offset
        return self.position

    def _fetch_block(self):
        start = self.position
        end = min(start + self.block_size, self.size) - 1
        expected_header = f"bytes {start}-{end}/{self.size}"
        for attempt in range(3):
            try:
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    timeout=(12, 30),
                    stream=True,
                )
                with response:
                    supplied_range = response.headers.get("Content-Range")
                    if response.status_code != 206 or supplied_range != expected_header:
                        raise OSError(f"Expected {expected_header}, got HTTP {response.status_code} {supplied_range}")
                    data = response.content
                    if len(data) != end + 1 - start:
                        raise OSError("Incomplete HTTP range")
                self.block_offset = start
                self.block = data
                return
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise

    def read(self, n=-1):
        remaining = max(0, self.size - self.position)
        requested = remaining if n < 0 else min(n, remaining)
        if requested > 128 * 1024**2:
            raise ValueError("Read is larger than expected for a single ZIP entry")
        output = bytearray()
        while len(output) < requested:
            at = self.position - self.block_offset
            if not 0 <= at < len(self.block):
                self._fetch_block()
                at = 0
            step = min(requested - len(output), len(self.block) - at)
            output.extend(self.block[at:at + step])
            self.position += step
        return bytes(output)

    def close(self):
        self.session.close()
        super().close()


def scan_entries(archive, kind, scan):
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = PurePosixPath(entry.filename)
        if kind == "processed":
            parts = path.parts
            scene = f"scan{scan}"
            if scene not in parts:
                continue
            index = parts.index(scene)
            relative = PurePosixPath(*parts[index - 1:])
        else:
            names = {
                "points": {f"stl{scan:03d}_total.ply"},
                "sample": {f"ObsMask{scan}_10.mat", f"Plane{scan}.mat"},
            }[kind]
            if path.name not in names:
                continue
            relative = (
                PurePosixPath("Points", "stl", path.name)
                if kind == "points" else PurePosixPath("ObsMask", path.name)
            )
        yield entry, relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=ARCHIVES)
    parser.add_argument("--scans", type=int, nargs="+", default=[24])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--split", choices=("small_overlap", "large_overlap"))
    parser.add_argument("--no-masks", action="store_true")
    parser.add_argument("--minimal", action="store_true", help="select the COLMAP initialization and training inputs")
    args = parser.parse_args()

    url = ARCHIVES[args.kind]
    print(f"{args.kind} {url}", flush=True)
    with RangeFile(url) as remote, zipfile.ZipFile(remote) as archive:
        for scan in args.scans:
            entries = list(scan_entries(archive, args.kind, scan))
            if args.kind == "processed" and args.split:
                entries = [(entry, p) for entry, p in entries if p.parts[0] == args.split]
            if not entries:
                raise ValueError(f"No entries for scan {scan}")
            total = sum(entry.compress_size for entry, _ in entries)
            print(f"scan{scan} {len(entries)} entries, {total / 1024**2:.2f} MiB compressed", flush=True)
            for entry, relative in entries:
                if args.list:
                    print(relative.as_posix(), entry.file_size)
                    continue
                if ".." in relative.parts or relative.is_absolute():
                    raise ValueError(f"Unsafe ZIP path {relative}")
                if args.no_masks and "mask" in relative.parts:
                    continue
                if args.minimal and args.kind == "processed":
                    member = PurePosixPath(*relative.parts[2:])
                    if not (
                        member.name in {"cameras.npz", "split.json", "fused.ply"}
                        or member.parts[0] in {"images", "sparse"}
                        or (member.parts[0] == "normals_metric3d" and member.suffix == ".npy")
                    ):
                        continue
                target = args.root.joinpath(*relative.parts)
                if target.exists() and target.stat().st_size == entry.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = target.with_suffix(target.suffix + ".partial")
                with archive.open(entry) as source, pending.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
                pending.replace(target)
                print(f"extracted {relative.as_posix()} {entry.file_size}", flush=True)


if __name__ == "__main__":
    main()
