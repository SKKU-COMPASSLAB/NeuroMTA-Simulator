"""Check measured resource counters used by V1/V2/V3 comparisons."""

import unittest

from neuromta.system.hardware.mesh_accelerator import MeshAccelerator, MeshAcceleratorConfig


class SpatialV3MeasurementTest(unittest.TestCase):
    def test_lightweight_noc_and_dma_counters_record_actual_queueing(self):
        device = MeshAccelerator(**MeshAcceleratorConfig.medium()).initialize()
        noc = device.icnt_context.simulator
        ids = device.global_context.config.ccg_tile_ids
        noc.send_request(ids[0], ids[3], 4096, current_cycle=0)
        noc.send_request(ids[1], ids[3], 4096, current_cycle=0)
        self.assertGreater(noc.scheduled_flit_bytes, 0)
        self.assertGreater(noc.queue_delay_cycles.get("physical_channel", 0), 0)

        memory = device.mem_context.simulator
        addr = device.mem_context.mem_addr_offset
        for index in range(64):
            memory.send_request(addr, 4096, index % 2 == 0, current_cycle=0)
        counters = memory.service_counters
        self.assertEqual(counters["scheduled_read_bytes"], 32 * 4096)
        self.assertEqual(counters["scheduled_write_bytes"], 32 * 4096)
        self.assertGreater(counters["request_queue_delay_cycles"], 0)


if __name__ == "__main__":
    unittest.main()
