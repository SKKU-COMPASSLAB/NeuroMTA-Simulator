"""Compare expanded Group mapping with conservative geometry and mapping reuse."""

import json
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from neuromta.system.software.utils import compiler_lib as lib, runtime_utils as ru
from neuromta.system.software.utils.descriptor import MeshMemoryType
from test_conv2d_plan import conv
from test_elementwise_plan import target


def benchmark():
    descriptor = conv(h=64, w=128, ci=64, co=128,
        ifm_tile=(1, 1, 32, 32), output_tile=(1, 1, 32, 32), weight_tile=(1, 1, 32, 32))
    plan = lib.compile_kernel_plan(descriptor, target(ld=256 * 1024, st=128 * 1024, mesh=(8, 8)))
    stats = SimpleNamespace(kernel_desc=descriptor, compiled_plan=plan, validate_execution_shape=lambda shape: None)
    bindings = [SimpleNamespace(is_placed=True, mem_type=MeshMemoryType.DEVICE_MEMORY) for _ in descriptor.input_tensors]
    mesh = np.arange(64).reshape(8, 8)
    expected = ru._map_command_groups(stats, mesh, bindings)

    def expanded_metadata(group_id):
        return plan.materialize_group(group_id)

    def paired_mapping(reuse):
        cache = {} if reuse else None
        # Producer sharding and pressure estimation request the same assignment.
        for _ in range(2):
            assignment = ru._map_command_groups(stats, mesh, bindings, group_mapping_cache=cache)
            assert sorted(group for groups in assignment.values() for group in groups) == list(range(plan.group_count))
            if reuse:
                assert assignment == expected

    results = {}
    for mode in ('enumeration', 'formulas', 'formulas_and_reuse'):
        samples = []
        for _ in range(5):
            if mode == 'enumeration':
                with patch.object(plan, 'group_metadata', side_effect=expanded_metadata):
                    begin = time.perf_counter()
                    paired_mapping(False)
                    samples.append(time.perf_counter() - begin)
            else:
                begin = time.perf_counter()
                paired_mapping(mode == 'formulas_and_reuse')
                samples.append(time.perf_counter() - begin)
        results[mode] = statistics.median(samples)
    return {'groups': plan.group_count, 'paired_mapping_median_seconds': results,
            'speedup': results['enumeration'] / results['formulas_and_reuse']}


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2))
