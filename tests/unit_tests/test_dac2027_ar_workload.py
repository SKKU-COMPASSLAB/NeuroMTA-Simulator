"""Real composite AR/VR graph contracts for the single-shot profiler."""

from dataclasses import asdict
import unittest

from scripts.dac2027.common.device_setup import create_device
from scripts.dac2027.common.runtime_setup import create_runtime
from scripts.dac2027.common.workload import ar, vr, load_workload_config


class CompositeWorkloadTest(unittest.TestCase):
    def test_default_ar_shapes_and_five_domains(self):
        config, _ = load_workload_config("ar")
        self.assertEqual(len(ar.build_requests(config)), 5)
        self.assertEqual(config.input_shape("speech.rec"), (1,128,512))
        self.assertEqual(config.output_shapes("object.det"), ((1,3549,85),))
        self.assertEqual(config.output_shapes("plane.det"), ((1,10,3),(1,192,256,11),(1,192,256,1)))
        device = create_device("medium").initialize()
        _, _, domains = create_runtime(device, "virtual", domain_size_ratio=config.domain_size_ratio, domain_ids=ar.DOMAIN_IDS)
        self.assertEqual([d.domain_id for d in domains], list("ABCDE"))
        self.assertEqual([d.ccg_tile_mesh.size for d in domains], [8,8,16,16,16])

    def test_real_kd_then_sr_in_one_workload_and_one_domain(self):
        import torch
        from neuromta.system.software.api import MeshDeviceRuntimeContext
        from neuromta.system.software.nn.emformer import Emformer
        from unittest.mock import patch

        torch.set_num_threads(1)
        config = ar.Config(speech_tokens=5, speech_input_dim=8, speech_num_layers=1, speech_num_heads=2,
                           speech_ffn_dim=16, speech_segment_length=3, speech_left_context_length=2,
                           speech_right_context_length=1, speech_max_memory_size=2)
        for name in ("sequential", "virtual", "spatial"):
            with self.subTest(scheduler=name):
                device = create_device("medium", ccg_ops_per_seconds=4e12).initialize()
                compiler, runtime, domains = create_runtime(device, name, domain_size_ratio=config.domain_size_ratio, domain_ids=ar.DOMAIN_IDS)
                observed, forward = [], Emformer.forward
                def capture(model, features, state=None):
                    observed.append(len(context.compiler._kernels))
                    self.assertIsNone(state)
                    return forward(model, features, state)
                with MeshDeviceRuntimeContext(device, (4,4), torch.bfloat16, runtime) as context:
                    with context.new_compiler_context(compiler(), domain_id=domains[0].domain_id if domains else None):
                        with patch.object(Emformer, "forward", capture):
                            outputs = ar.build_workload("speech.pipeline", config)
                        raw = context.compiler._kernels
                        keyword_store = next(i for i,k in enumerate(raw) if outputs[0] in k.output_tensors)
                        self.assertEqual(observed, [keyword_store + 1])
                        self.assertEqual([t.shape for t in outputs], [(1,12),(1,5,8)])
                self.assertEqual(len(runtime.workloads), 1)
                count = len(runtime.workloads[0].compiled_workload.kernel_stats_map)
                self.assertEqual(runtime.run(collect_jobs=False), count)
                logs = runtime.workloads[0].kernel_log
                store = next(k for k in logs if outputs[0] in k.compiled_kernel.kernel_desc.output_tensors)
                speech = next(k for k in logs if any("emformer.Emformer" in getattr(t,"parameter_id", "") for t in k.compiled_kernel.kernel_desc.input_tensors))
                self.assertGreaterEqual(speech.start_cycle, store.completion_cycle)

    def test_real_eye_pipeline_compiles_as_one_request(self):
        import torch
        from neuromta.system.software.api import MeshDeviceRuntimeContext
        from neuromta.system.software.implementation.sequential import SequentialCompiler, SequentialRuntime
        config = vr.Config(segmentation_image_size=(16,16), gaze_image_size=(16,16))
        device = create_device("medium").initialize()
        runtime = SequentialRuntime(device)
        with MeshDeviceRuntimeContext(device, (32,32), torch.bfloat16, runtime) as context:
            with context.new_compiler_context(SequentialCompiler()):
                outputs = vr.build_workload("eye.pipeline", config)
        self.assertEqual([t.shape for t in outputs], [(1,16,16,4),(1,3)])
        self.assertEqual(len(runtime.workloads), 1)
        # No separate eye.segmentation or gaze.estimation request is submitted.
        self.assertEqual([r["workload_kind"] for r in vr.build_requests(config)], ["hand.track","eye.pipeline"])


if __name__ == "__main__":
    unittest.main()
