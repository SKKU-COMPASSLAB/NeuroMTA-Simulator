# Compact compiler verification

Production code uses `neuromta.system.software.utils.compiler_lib` exclusively.
`legacy_compiler_reference.py` is a frozen test oracle, copied from the expanded
compiler (SHA256 `b3f6e6919eb1fad24dfcf831f12e995228e22d25f4752cee667274b067881290`).
It is not a production backend. `legacy_runtime_reference.py` adapts that oracle
to the runtime call interface and supports tests that deliberately mutate concrete
commands; production code does not import either module.

Use the repository's `neuromta` Python environment and:

```bash
export PYTHONPATH=.:srcs:tests/compiler_lib_tests
python -m unittest discover -s tests/compiler_lib_tests -p 'test_*.py'
python tests/compiler_lib_tests/validate_compact_plans.py --suite all --output-dir .tmp/compiler_step4_descriptors
python tests/compiler_lib_tests/validate_materialized_plans.py --suite all --models --output-dir .tmp/compiler_step4_materialized
python tests/compiler_lib_tests/validate_materialized_plans.py --suite memory --memory --output-dir .tmp/compiler_step4_memory
python tests/compiler_lib_tests/benchmark_materialized_plans.py --output-dir .tmp/compiler_step4
```

The full-size prefill cases compare physical kernels without simulating every
cycle; use `--simulate-large-prefill` to additionally execute those expensive
cases. Model checks compare individual extracted CNN kernels, not full request
streams. CPU medians exclude the simulation engine; tracemalloc measurements
record phase-local Python allocation peaks, not process RSS.

## Group access metadata

`group_metadata()` and `mapping_metadata()` describe conservative root-storage
boxes. They do not expand Commands, packets, tile-coordinate sets or repeated
Chunk recipes. Exact buffer lifetimes and diagnostic work/byte counts belong to
`materialize_group()` results. Access checks require containment of actual LD
accesses rather than equality with an exact bounding box or hole flag.

`test_group_metadata.py` covers all six families, padding, interpolation and
reindexing, guards against execution/tile expansion during metadata queries,
and verifies view-coordinate bounds. `test_runtime_prefetch.py` checks whole-tile
reuse between distinct Groups, capacity-limited region expansion and execution
barriers. Repeated LDs or aliases inside one Group do not create prefetch reuse.
N-D prefetch regressions cover sparse depthwise channel regions, disjoint/partial
overlap, capacity splits and reshaped aliases without Command expansion. Selected
tiles are resolved only after region intersection and remain capacity bounded.

The test runtime adapter shares conservative scheduling metadata with the compact
plan while retaining independently generated oracle Commands and buffer lifetimes.
Physical execution comparisons therefore validate materialization under the same
mapping/prefetch policy; geometry coverage is checked independently against actual
LD tile references.
