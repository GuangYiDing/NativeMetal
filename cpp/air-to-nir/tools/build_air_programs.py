#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
"""Compiles the programs a device has asked for once more on this machine, for the driver version of this tree.

  build_air_programs.py --entries DIR [--entries DIR ...] --libraries PATH... --build-tag TAG
                        --mesa-src SRC --mesa-build BUILD --out STAGE [--chip 0x44050a31] [--jobs N]

DIR: shader stores copied from the device; entries of any driver version count that say which program they are (store format
12 on). PATH: the system's libraries (a folder is searched for *.metallib). STAGE gets the entries; pack_air_cache.py packs
them. A program whose library is not there (made from source while a program ran) is named and left out.

The result is only good when this machine compiles exactly as the device's driver does. So:
- the tree must be at the driver's commit, Mesa at its pin with patches/000*.patch, TAG the driver's build tag;
- both must be built by clang, as the driver is. Built by g++, the same sources give other machine code for most programs,
  because g++ evaluates the arguments of a function in another order (the script refuses such a Mesa);
- every program the device has compiled itself with this version is compared, byte by byte. One difference (exit code 1), and
  STAGE must not be used: then pack the device's own entries alone. The usual reason is the sort of the C library: Mesa leaves the
  order of equal elements to it in two places, which decides the registers of about 2 % of the programs.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_air_cache  # noqa: E402
import precompile_corpus  # noqa: E402


def compare(device: list, stage: list) -> tuple[int, list]:
    """How many programs both have, and those whose code or tables differ."""
    built = {e.key: e for e in stage}
    both = [e for e in device if e.key in built]
    return len(both), [(e, built[e.key]) for e in both if e.code != built[e.key].code]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entries", type=Path, required=True, action="append")
    ap.add_argument("--libraries", required=True, nargs="+")
    ap.add_argument("--build-tag", required=True)
    ap.add_argument("--mesa-src", required=True)
    ap.add_argument("--mesa-build", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chip", default="0x44050a31")
    ap.add_argument("--jobs", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        print(f"ERROR: {args.out} is not empty", file=sys.stderr)
        return 2
    try:
        precompile_corpus.require_clang(args.mesa_build)
        with tempfile.TemporaryDirectory(prefix="nm_air_programs_") as tmp:
            programs, tool = Path(tmp) / "programs.jsonl", Path(tmp) / "nm_air_build_programs"
            print(pack_air_cache.list_programs(args.entries, args.build_tag, programs))
            precompile_corpus.build_worker(args.mesa_src, args.mesa_build, str(tool), args.build_tag, "nm_air_build_programs.cpp")
            cmd = [str(tool), "--programs", str(programs), "--out", str(args.out), "--chip", args.chip]
            if args.jobs:
                cmd += ["--threads", str(args.jobs)]
            r = subprocess.run(cmd + ["--libraries", *args.libraries], stdout=subprocess.PIPE, text=True)
            counts = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"built {counts['built']} of {counts['programs']} programs from {counts['libraries']} libraries; the compiler refused "
          f"{counts['refused']}, {counts['not_made']} could not be made again")
    if r.returncode != 0:
        print(f"ERROR: {counts['other_key']} requests do not have the key of the entry they were made from: STAGE must not be used", file=sys.stderr)
        return 1
    revision, chip = counts["revision"], int(args.chip, 0)
    device = [e for e in pack_air_cache.read_entries(args.entries)[0] if e.revision == revision and e.chip == chip]
    both, different = compare(device, pack_air_cache.read_entries([args.out])[0])
    for mine, here in different[:10]:
        print(f"other code: {mine.path} and {here.path}", file=sys.stderr)
    if different:
        print(f"ERROR: {len(different)} of {both} programs are not what the device's driver makes of them: STAGE must not be used", file=sys.stderr)
        return 1
    print(f"{both} of them the device has compiled itself with this version: all equal" if both else
          "NOT CHECKED: the device has compiled none of them with this version yet; compare before the result is used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
