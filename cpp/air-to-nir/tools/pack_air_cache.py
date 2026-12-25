#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Shader store entries -> one read-only pack (NMAIRPK1) for the driver's bundle, or the list of their programs.

  pack_air_cache.py --stage-dir DIR [--stage-dir DIR ...] --build-tag TAG --chip 0x44050a31 --out air-cache.nmpack
  pack_air_cache.py --stage-dir DIR [--stage-dir DIR ...] --list programs.jsonl [--build-tag TAG]

DIR: folders with entries at any depth, <hash>.nmir3 and, as programs in a sandbox keep them, functions<number>.data.

A pack is for one driver version and one chip: TAG is what the driver writes as rev= in its nmv2-air-cache log line. A store
keeps the entries of older versions, so everything else is left out and counted; when nothing is left, no pack is made. An
entry that is cut off or damaged is left out too. Of two folders with the same program the first one wins.

The list has one line per program, whatever version compiled it (entries before format 12 do not say which program they are);
build_air_programs.py compiles it for another version. Pack and list hold what was made from the system's own programs: they
stay on the machine they were made on.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import re
import struct
import sys
from pathlib import Path

NMAC_MAGIC = 0x43414D4E
PACK_MAGIC = b"NMAIRPK1"
REVISION_MARK = "+build-"  # air_to_nir/compiler_revision.h: what follows is the build tag and the words that are not at their default
K_PACK_MAX_ENTRIES = 1 << 20
K_MAX_CACHE_FILE_BYTES = 64 * 1024 * 1024
K_PACK_MAX_FILE_BYTES = 256 * 1024 * 1024
ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.nmir3|functions[0-9]+\.data")


class Entry:
    """One store entry (air_cache.cpp, nm_air_cache_store): 128 bytes of header, then the payload."""

    def __init__(self, path: Path, blob: bytes):
        if not 128 < len(blob) <= K_MAX_CACHE_FILE_BYTES:
            raise ValueError(f"{len(blob)} bytes")
        words = struct.unpack_from("<16I", blob, 0)
        if words[0] != NMAC_MAGIC or words[4] != len(blob) - 128 or words[5] + words[14] > words[4]:
            raise ValueError("no entry")
        if hashlib.sha256(blob[:96] + blob[128:]).digest() != blob[96:128]:
            raise ValueError("checksum")
        self.path = path
        self.blob = blob
        self.chip = words[3]
        self.key = blob[64:96]
        self.revision = blob[128 : 128 + words[5]].decode("latin-1")
        self.description = blob[len(blob) - words[14] :].decode() if words[14] else ""
        # what the driver uses: everything but the description, the lengths it is counted in and the checksum
        self.code = blob[:16] + blob[20:56] + blob[60:96] + blob[128 : len(blob) - words[14]]

    @property
    def tag(self) -> str:
        return self.revision.partition(REVISION_MARK)[2]


def read_entries(stage_dirs: list[Path]) -> tuple[list[Entry], int]:
    """The entries under the folders, in the order of the folders, and how many files are damaged."""
    entries, broken = [], 0
    for stage_dir in stage_dirs:
        if not stage_dir.is_dir():
            raise ValueError(f"{stage_dir} is no folder")
        for p in sorted(stage_dir.rglob("*")):
            if not ENTRY_NAME.fullmatch(p.name) or not p.is_file():
                continue
            try:
                entries.append(Entry(p, p.read_bytes()))
            except ValueError:
                broken += 1
    return entries, broken


def write_pack(entries: dict[bytes, bytes], out_path: Path) -> tuple[int, str]:
    keys = sorted(entries.keys())
    count = len(keys)
    table_end = 16 + count * 48
    total_bytes = table_end + sum(len(entries[k]) for k in keys)
    if count > K_PACK_MAX_ENTRIES or total_bytes > K_PACK_MAX_FILE_BYTES:
        raise ValueError(f"{count} programs with {total_bytes} bytes are more than a pack may hold ({K_PACK_MAX_FILE_BYTES} bytes)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    h = hashlib.sha256()
    with tmp_path.open("wb") as f:
        hdr = PACK_MAGIC + struct.pack("<II", count, 0)
        f.write(hdr)
        h.update(hdr)
        offset = table_end
        for key in keys:
            sz = len(entries[key])
            rec = key + struct.pack("<QQ", offset, sz)
            f.write(rec)
            h.update(rec)
            offset += sz
        for key in keys:
            blob = entries[key]
            f.write(blob)
            h.update(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return total_bytes, h.hexdigest()


def pack_dirs(stage_dirs: list[Path], build_tag: str, chip: int, out_path: Path) -> str:
    entries, broken = read_entries(stage_dirs)
    taken: dict[bytes, Entry] = {}
    other_tags: collections.Counter[str] = collections.Counter()
    other_chips = twice = 0
    for e in entries:
        if e.tag != build_tag:
            other_tags[e.tag or e.revision] += 1
        elif e.chip != chip:
            other_chips += 1
        elif e.key not in taken:
            taken[e.key] = e
        elif taken[e.key].code == e.code:
            twice += 1
        else:
            raise ValueError(f"two entries of this version differ for the same program: {taken[e.key].path} and {e.path}")
    left_out = f"left out: {sum(other_tags.values())} of other versions" + "".join(f", {n} of {t}" for t, n in other_tags.most_common(4))
    left_out += f"; {other_chips} for other chips; {broken} damaged; {twice} there twice"
    if not taken:
        raise ValueError(f"no entry of version {build_tag} for chip 0x{chip:08x} among {len(entries)}; no pack made ({left_out})")
    size, sha = write_pack({k: e.blob for k, e in taken.items()}, out_path)
    return (f"{out_path}: {len(taken)} programs of version {build_tag} for chip 0x{chip:08x}, {size / (1024 * 1024):.2f} MiB, sha256={sha}\n"
            f"{left_out}")


def list_programs(stage_dirs: list[Path], build_tag: str | None, out_path: Path) -> str:
    entries, broken = read_entries(stage_dirs)
    entries.sort(key=lambda e: e.tag != build_tag)  # of a program known in several versions, the one of this version
    lines: dict[str, str] = {}
    for e in entries:
        if e.description and e.description not in lines:
            # beside what it is: the entry it comes from, so that the request made again can be checked against its key
            lines[e.description] = f'{e.description[:-1]},"revision":"{e.revision}","chip":{e.chip},"key":"{e.key.hex()}"}}\n'
    if not lines:
        raise ValueError(f"none of {len(entries)} entries says which program it is (they do from store format 12 on)")
    out_path.write_text("".join(lines.values()), encoding="utf-8")
    unnamed = sum(not e.description for e in entries)
    return f"{out_path}: {len(lines)} programs out of {len(entries)} entries ({unnamed} do not say which one, {broken} damaged)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage-dir", type=Path, required=True, action="append")
    ap.add_argument("--build-tag")
    ap.add_argument("--chip", type=lambda s: int(s, 0))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list", type=Path)
    args = ap.parse_args()
    if bool(args.out) == bool(args.list) or (args.out and (not args.build_tag or args.chip is None)):
        ap.error("either --out with --build-tag and --chip, or --list")
    try:
        if args.out:
            print(pack_dirs(args.stage_dir, args.build_tag, args.chip, args.out))
        else:
            print(list_programs(args.stage_dir, args.build_tag, args.list))
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
