#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
"""The read-only shader pack from end to end, without Mesa and without a device: entries stored by two driver versions
(test_air_pack.cpp built with two build tags), tools/pack_air_cache.py, and the driver's reader.

  test_air_pack.py [--cxx CXX] [--work DIR]      exit code 0: all passed
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

AIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AIR / "tools"))
import pack_air_cache  # noqa: E402

A, B = "aaaaaaaaaaaa", "bbbbbbbbbbbb"
CHIP, OTHER_CHIP = "0x44050a31", "0x43050a01"
failed = 0


def check(what, ok, more=""):
    global failed
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}: pack, {what}{'' if ok else ': ' + str(more)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxx", default=os.environ.get("CXX", "clang++"))
    ap.add_argument("--work", type=Path)
    args = ap.parse_args()
    w = args.work or Path(tempfile.mkdtemp(prefix="nm_air_pack_"))
    w.mkdir(parents=True, exist_ok=True)
    for tag in (A, B):
        subprocess.check_call([*args.cxx.split(), "-std=c++20", "-O1", "-Wall", "-Wextra", "-Wno-missing-field-initializers", "-Werror",
                               "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", f'-DNM_AIR_BUILD_TAG="{tag}"',
                               f"-I{AIR}/include", f"-I{AIR}/src", f"{AIR}/tests/test_air_pack.cpp", f"{AIR}/src/air_cache.cpp",
                               f"{AIR}/src/mtlb_parser.cpp", "-o", str(w / tag)])

    def driver(tag, *a):
        return subprocess.run([str(w / tag), *map(str, a)], capture_output=True, text=True, check=True).stdout.strip()

    def store(tag, where, first, count, chip=CHIP):
        assert driver(tag, "store", where, chip, first, count) == f"stored={count}"

    def read(tag, pack, first, count, chip=CHIP):
        return dict(x.split("=") for x in driver(tag, "read", pack, chip, first, count).split())

    def pack(tag, out, *dirs, chip=CHIP):
        cmd = [sys.executable, str(AIR / "tools/pack_air_cache.py"), "--build-tag", tag, "--chip", chip, "--out", str(out)]
        r = subprocess.run(cmd + [x for d in dirs for x in ("--stage-dir", str(d))], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    # A store as a device has it after an update: 40 programs of version a, 30 of version b (20 of them the same ones), some for
    # another chip, what programs in a sandbox kept under other names, and a file cut off by a power loss.
    dev = w / "device"
    store(A, dev / "NMAdrenoMetal.cache/air-v3", 0, 40)
    store(B, dev / "NMAdrenoMetal.cache/air-v3", 20, 30)
    store(A, dev / "NMAdrenoMetal.cache/air-v3", 0, 5, OTHER_CHIP)
    boxed = dev / "C/com.example.browser/com.apple.metal/NativeAdrenoMetalV2-air-cache"
    boxed.mkdir(parents=True)
    store(A, boxed, 100, 12)
    names = sorted(p.name for p in boxed.iterdir())
    check("a sandboxed program keeps functions<number>.data", len(names) == 12 and all(n.startswith("functions") and n.endswith(".data") for n in names), names[:2])
    torn = next(iter(sorted((dev / "NMAdrenoMetal.cache/air-v3").rglob("*.nmir3"))))
    whole = torn.read_bytes()
    cut = w / "torn"
    cut.mkdir()
    (cut / torn.name).write_bytes(whole[: len(whole) // 2])

    # Each version gets a pack of its own out of the same store.
    rc, text = pack(A, w / "a.nmpack", dev, cut)
    check("of a mixed store only the wanted version and chip are packed", rc == 0 and "52 programs" in text and "30 of bbbbbbbbbbbb" in text and
          "5 for other chips" in text and "1 damaged" in text, text)
    r = read(A, w / "a.nmpack", 0, 40)
    check("every program is there, with its code and tables", r["right"] == "40" and r["wrong"] == "0", r)
    r = read(A, w / "a.nmpack", 100, 12)
    check("those of the sandboxed program too", r["right"] == "12", r)
    r = read(A, w / "a.nmpack", 500, 10)
    check("others are not", r == {"right": "0", "wrong": "0", "miss": "10", "mismatch": "0", "corrupt": "0"}, r)
    check("the pack names its version", driver(A, "info", w / "a.nmpack", CHIP).startswith("fits programs=52 ") and
          driver(A, "info", w / "a.nmpack", CHIP).endswith("+build-" + A), driver(A, "info", w / "a.nmpack", CHIP))

    # A pack of another version or for another chip is never used.
    r = read(B, w / "a.nmpack", 0, 60)
    check("another version finds nothing in it", r["right"] == r["wrong"] == "0", r)
    check("and is told so", driver(B, "info", w / "a.nmpack", CHIP).startswith("other "))
    r = read(A, w / "a.nmpack", 0, 40, OTHER_CHIP)
    check("another chip finds nothing in it", r["right"] == r["wrong"] == "0", r)
    rc, text = pack(B, w / "b.nmpack", dev)
    r = read(B, w / "b.nmpack", 20, 30)
    check("version b gets all of its own", rc == 0 and r["right"] == "30", (text, r))

    # A pack somebody else made of everything there is: each program is still checked by itself.
    entries, _ = pack_air_cache.read_entries([dev])
    pack_air_cache.write_pack({e.key: e.blob for e in entries}, w / "mixed.nmpack")
    ra, rb = read(A, w / "mixed.nmpack", 0, 40), read(B, w / "mixed.nmpack", 20, 30)
    check("a mixed pack serves both versions, each its own", ra["right"] == "40" and rb["right"] == "30" and ra["wrong"] == rb["wrong"] == "0", (ra, rb))
    lie = {e.key: e.blob for e in entries if e.tag == A and e.chip == int(CHIP, 0)}
    other = {e.key: e.blob for e in entries if e.tag == B}
    pack_air_cache.write_pack(dict(zip(sorted(lie), (other[k] for k in sorted(other)))), w / "lie.nmpack")
    r = read(A, w / "lie.nmpack", 0, 40)
    check("entries of b under keys of a are refused", r["right"] == r["wrong"] == "0" and int(r["mismatch"]) > 0, r)

    # What cannot be a pack.
    rc, text = pack("cccccccccccc", w / "c.nmpack", dev)
    check("no pack when nothing of the version is there", rc == 1 and not (w / "c.nmpack").exists() and "no pack made" in text, text)
    good = (w / "a.nmpack").read_bytes()
    for name, data in (("bad magic", b"NMAIRPK2" + good[8:]), ("cut off in the table", good[:1000]), ("empty", b""),
                       ("too many programs", good[:8] + struct.pack("<I", 1 << 24) + good[12:])):
        (w / "bad.nmpack").write_bytes(data)
        r = read(A, w / "bad.nmpack", 0, 40)
        check(f"a broken pack is refused ({name})", r["right"] == r["wrong"] == "0" and driver(A, "info", w / "bad.nmpack", CHIP).startswith("broken"), r)
    flipped = bytearray(good)
    for i in range(16 + 52 * 48 + 200, len(good), 97):
        flipped[i] ^= 1
    (w / "bad.nmpack").write_bytes(bytes(flipped))
    r = read(A, w / "bad.nmpack", 0, 40)
    check("a damaged program is refused", r["right"] == r["wrong"] == r["miss"] == "0", r)
    check("no pack, no harm", driver(A, "info", w / "none.nmpack", CHIP).startswith("none ") and read(A, w / "none.nmpack", 0, 3)["miss"] == "3")

    # The same program twice: the same code is fine, other code is a finding.
    twin = w / "twin"
    shutil.copytree(dev / "NMAdrenoMetal.cache", twin)
    rc, text = pack(A, w / "twice.nmpack", dev, twin)
    check("a program that is there twice is packed once", rc == 0 and "52 programs" in text and "40 there twice" in text, text)
    victim = next(e for e in pack_air_cache.read_entries([twin])[0] if e.tag == A and e.chip == int(CHIP, 0))
    at = 128 + struct.unpack_from("<I", victim.blob, 20)[0] + 700
    blob = bytearray(victim.blob)
    blob[at] ^= 1
    blob[96:128] = __import__("hashlib").sha256(bytes(blob[:96] + blob[128:])).digest()
    victim.path.write_bytes(bytes(blob))
    rc, text = pack(A, w / "conflict.nmpack", dev, twin)
    check("other code for the same program stops the tool", rc == 1 and "differ for the same program" in text and not (w / "conflict.nmpack").exists(), text)

    # The list: each program once, whatever version compiled it, with what it takes to ask for it again.
    listed = w / "programs.jsonl"
    text = pack_air_cache.list_programs([dev], A, listed)
    rows = [json.loads(x) for x in listed.read_text().splitlines()]
    byname = {r["fn"]: r for r in rows}
    check("the list names every program once", len(rows) == len(byname) == 62, text)
    f7 = byname["f7"]
    check("with constants, workgroup size, library and code", f7["fcs"] == [[1, f7["fcs"][0][1], "07000000"], [11, f7["fcs"][1][1], "07000000"], [21, f7["fcs"][2][1], "07000000"]] and
          f7["local_size"] == [1, 0, 0] and len(f7["lib"]) == len(f7["code"]) == 64, f7)
    check("and the entry of the wanted version", all(byname[f"f{n}"]["revision"].endswith(A) for n in range(40)) and byname["f45"]["revision"].endswith(B))
    if not args.work:
        shutil.rmtree(w)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
