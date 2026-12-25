#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Verify pinned upstream Mesa XML sources and bit-for-bit reproducibility of generated headers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

MESA_REPO = "https://gitlab.freedesktop.org/mesa/mesa"
# Register headers of the A7XX emitter, and of the A8XX emitter (newer Mesa; the shader compiler is built from it too).
PINS = [
    {
        "commit": "85fda3b36405bcaea8bffc64aa4f2651dc90770d",
        "tree": "b72ff1eb2138026ed6aba524770899faabf7d7c8",
        "registers": "cpp/pm4-a740/third_party/mesa-registers",
        "manifest": "manifests/mesa_pin.json",
        "provenance": "Clean upstream src/freedreno/registers + src/freedreno/common/freedreno_pm4.h from UniXNU adreno-compiler-inputs.json pin",
    },
    {
        "commit": "1b7dfc3d56f45fedf0c2c76cf12c6804b3c45e49",
        "tree": "b7eb8787f9d499670539a56cf22f57748a579eae",
        "registers": "cpp/pm4-a740/third_party/mesa-registers-a8xx",
        "manifest": "manifests/mesa_pin_a8xx.json",
        "provenance": "Clean upstream src/freedreno/registers + src/freedreno/common/freedreno_pm4.h from mesa/mesa main 1b7dfc3d56f45fedf0c2c76cf12c6804b3c45e49",
        "extra_specs": [
            ("adreno/a8xx_enums.xml", "c-defines", "a8xx_enums.xml.h"),
            ("adreno/a8xx_descriptors.xml", "c-defines", "a8xx_descriptors.xml.h"),
        ],
    },
]

GEN_SPECS = [
    ("adreno/a6xx.xml", "c-defines", "a6xx.xml.h"),
    ("adreno/a6xx.xml", "c-pack-structs", "a6xx-pack.xml.h"),
    ("adreno/a6xx_descriptors.xml", "c-defines", "a6xx_descriptors.xml.h"),
    ("adreno/a6xx_enums.xml", "c-defines", "a6xx_enums.xml.h"),
    ("adreno/a7xx_enums.xml", "c-defines", "a7xx_enums.xml.h"),
    ("adreno/a7xx_perfcntrs.xml", "c-defines", "a7xx_perfcntrs.xml.h"),
    ("adreno/adreno_common.xml", "c-defines", "adreno_common.xml.h"),
    ("adreno/adreno_control_regs.xml", "c-defines", "adreno_control_regs.xml.h"),
    ("adreno/adreno_pipe_regs.xml", "c-defines", "adreno_pipe_regs.xml.h"),
    ("adreno/adreno_pm4.xml", "c-defines", "adreno_pm4.xml.h"),
    ("adreno/adreno_pm4.xml", "c-pack-structs", "adreno-pm4-pack.xml.h"),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify(pin: dict) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    reg_root = repo_root / pin["registers"]
    specs = GEN_SPECS + pin.get("extra_specs", [])
    xml_root = reg_root / "xml"
    gen_root = reg_root / "generated"
    gen_py = xml_root / "gen_header.py"

    write_manifest = "--write-manifest" in sys.argv
    manifest_path = repo_root / pin["manifest"]

    repro_results = {}
    mismatches = []

    for xml_rel, mode, hdr_name in specs:
        xml_path = xml_root / xml_rel
        hdr_path = gen_root / hdr_name
        cmd = [
            sys.executable,
            str(gen_py),
            "--rnn",
            str(xml_root),
            "--xml",
            str(xml_path),
            mode,
        ]
        env = dict(os.environ, PYTHONHASHSEED="0")
        proc = subprocess.run(cmd, capture_output=True, check=True, env=env)
        regen_bytes = proc.stdout
        if "--regenerate" in sys.argv:
            hdr_path.write_bytes(regen_bytes)
        stored_bytes = hdr_path.read_bytes()
        regen_sha = sha256_bytes(regen_bytes)
        stored_sha = sha256_bytes(stored_bytes)
        match = regen_bytes == stored_bytes
        repro_results[hdr_name] = {
            "xml_source": xml_rel,
            "mode": mode,
            "bytes": len(stored_bytes),
            "sha256": stored_sha,
            "reproduced_bit_exact": match,
        }
        if not match:
            mismatches.append((hdr_name, stored_sha, regen_sha))

    # Also hash freedreno_pm4.h and XML sources
    extra_files = {}
    for p in sorted(xml_root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(reg_root))
            extra_files[rel] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_bytes(p.read_bytes()),
            }
    pm4_h = gen_root / "freedreno_pm4.h"
    extra_files["generated/freedreno_pm4.h"] = {
        "bytes": pm4_h.stat().st_size,
        "sha256": sha256_bytes(pm4_h.read_bytes()),
    }

    manifest = {
        "schema": "nativemetal-mesa-pin/v1",
        "mesa_repository": MESA_REPO,
        "mesa_commit": pin["commit"],
        "mesa_tree": pin["tree"],
        "provenance": pin["provenance"],
        "all_headers_bit_exact_reproduced": len(mismatches) == 0,
        "generated_headers": repro_results,
        "source_files": extra_files,
    }

    # The Mesa patches that the compiler needs on top of its pin: kept by hand, not derived.
    if manifest_path.is_file():
        carried = json.loads(manifest_path.read_text()).get("carried_mesa_patches")
        if carried is not None:
            manifest["carried_mesa_patches"] = carried

    if write_manifest:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    elif manifest_path.is_file():
        expected = json.loads(manifest_path.read_text())
        for hdr, info in expected["generated_headers"].items():
            if repro_results[hdr]["sha256"] != info["sha256"]:
                mismatches.append((hdr, info["sha256"], repro_results[hdr]["sha256"]))

    if mismatches:
        for hdr, exp, got in mismatches:
            print(f"MISMATCH {hdr}: expected={exp} got={got}", file=sys.stderr)
        return 1

    print(
        f"PASS: all {len(specs)} Mesa XML headers bit-exact reproduced from pinned commit {pin['commit']}"
    )
    return 0


def main() -> int:
    return max(verify(pin) for pin in PINS)


if __name__ == "__main__":
    raise SystemExit(main())
