# MSKL Hub - agent & contributor rules

The contract for this repository is [docs/DESIGN.md](docs/DESIGN.md) and
[docs/HUB_LAYOUT.md](docs/HUB_LAYOUT.md). Read both before changing anything that
touches `metadata.json`, the plan codec, or the variant layout.

## Invariants

1. **The plan is a generated fact.** `mskl_gen/model_gen.json` is the plan the
   skel was compiled against. Never re-derive a shape, a size, the table
   geometry or `pf_row_floats` from a formula: the values moved between spec
   revisions, and a wrong one is refused by the device as `AEE_EBADPARM` with no
   explanation. `ModelPlan` raises `PlanError` rather than guessing.
2. **The digest covers everything shipped.** The Hub's `DigestValidator` rejects
   a file it cannot find in `metadata.digest.files` ("Unknown file: …"). Write
   generated files (the card) *before* hashing; exclude only interpreter
   byproducts, and do so consistently in the packager, the test and the verifier.
3. **Kernel code uses relative imports.** The Hub loader imports
   `build/<variant>/__init__.py` as a bare module, so absolute
   `import mskl_hub` resolves against whatever is already in `sys.modules`.
   `tests/test_contract.py` asserts this statically.
4. **The FastRPC interface is the artifact's name.** `lib<iface>_skel.so`
   implies `<iface>`. A signed Windows catalog covers the exact filename, so
   never rename a `.so` without re-signing; `builds/build.py --iface mskl`
   produces the new name from the build.
5. **Vendored sources carry a record.** Run `tools/vendor_mskl.py` after a
   kernel update; `tools/check_mskl.py` must print OK.

## Gates

```sh
python tools/check_mskl.py                       # vendored kernel matches its record
python -m ruff check mskl_hub builds tools tests app   # lint
python -m pytest tests/test_contract.py          # no device needed
python -m pytest tests/test_device.py -m device  # Snapdragon + packed arena
python -m mskl_hub.cli verify build/sdk-v73      # Hub compliance of a variant
python tools/publish.py ... --dry-run            # what would be published
```

A change to the plan codec is not done until
`tests/test_contract.py::test_plan_reproduces_compiled_layout_byte_for_byte`
passes against a real `layout.bin`: that test is the only thing standing between
a refactor and a silent 128-byte misalignment on the device.
