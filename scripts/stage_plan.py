"""Pin the plan a *staged* skel was compiled against.

The deployed images predate several generated facts in the current tree:

* ``spec_hash``     -- the digest of the model spec revision that built it;
* ``pf_row_floats`` -- the prefill work-area width (layout header word 26);
* the offset-table geometry, which grew from a 34-word head to a 45-word head;
* the per-region sizes, which moved as specs were retuned (state, conv, GDN).

All of them are recoverable from the layout header the build itself produced --
``layout.bin`` -- which is the authoritative record, because it is exactly what
the runtime was fed. The current generator's values are *not* used: that is the
drift this whole design exists to prevent.

usage: python scripts/stage_plan.py <model_gen.json> <layout.bin> <out.json> <hexmo tree>
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

LAYOUT_MAGIC = 0x35335131

# The offset-table head of the pre-ABI-4 generator: table[0] = layer count,
# table[1..23] = the dense state slots, table[24..27] = the repack/sign words,
# then T_HEAD=31, T_EMBED=32, T_FNORM=33, layers from 34, plan words after.
LEGACY_HEAD = {"t_repack_head": 24, "t_repack_mixout": 25, "t_sign_hidden": 26,
               "t_sign_inter": 27, "t_head": 31, "t_embed": 32, "t_fnorm": 33,
               "t_layer0": 34, "table_per_layer": 16}

# Layout header word index -> the plan key it pins.
HEADER_FIELDS = {
    3: "kv_off", 4: "gdn_off", 5: "conv_off", 6: "rope_off", 7: "table_off",
    8: "state_off", 9: "state_bytes", 10: "total", 13: "table_words",
    14: "rope_bytes", 15: "kv_bytes", 16: "gdn_bytes", 17: "conv_bytes",
    18: "ctx", 19: "vocab", 20: "hidden", 21: "layers", 22: "n_attn",
    23: "n_gdn", 24: "act_stride", 25: "spec_hash", 26: "pf_row_floats",
}


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    gen, layout, out, hexmo = (Path(p) for p in argv[1:])
    plan = json.loads(gen.read_text())
    raw = layout.read_bytes()
    header = struct.unpack("<27I", raw[:108])
    if header[0] != LAYOUT_MAGIC:
        raise SystemExit(f"{layout}: bad magic {header[0]:08x}, not a MSKL layout")

    n_layers, table_words = header[21], header[13]
    head = dict(LEGACY_HEAD)
    expected = head["t_layer0"] + n_layers * (head["table_per_layer"] + 1)
    if table_words != expected:
        raise SystemExit(
            f"{layout}: {table_words} table words do not fit the legacy geometry ({expected})"
        )

    # Shapes and region sizes come from the header, not from the current tree.
    plan["spec_hash"] = f"{header[25]:08x}"
    sizes = plan.setdefault("sizes", {})
    for word, key in ((15, "kv_bytes"), (16, "gdn_bytes"), (17, "conv_bytes"),
                      (14, "rope_bytes"), (9, "state_bytes"), (24, "act_stride"),
                      (26, "pf_row_floats")):
        sizes[key] = header[word]
    plan["ctx"], plan["vocab"], plan["hidden"] = header[18], header[19], header[20]
    plan["table"] = dict(head, table_words=table_words)
    plan["region_offsets"] = {
        "kv_off": header[3], "gdn_off": header[4], "conv_off": header[5],
        "rope_off": header[6], "table_off": header[7], "state_off": header[8],
        "total": header[10],
    }
    try:
        rev = subprocess.run(
            ["git", "-C", str(hexmo), "rev-list", "-1", "--before", "2026-11-18T17:00:00", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        plan["staged_from"] = {"revision": rev, "image": "deployed v73 build"}
    except Exception:
        pass
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"plan spec_hash={plan['spec_hash']} pf_row_floats={sizes['pf_row_floats']} "
          f"table_words={table_words} t_layer0={head['t_layer0']} "
          f"state_bytes={sizes['state_bytes']} total={header[10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
