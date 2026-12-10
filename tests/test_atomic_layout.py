"""Reject hidden single-fault conflicts and out-of-receptive-field effects."""

from types import SimpleNamespace
import unittest

import numpy as np

from training_data.planar_488.atomic_layout import (
    ATOMIC_COLORED_EMBEDDING,
    AtomicEmbedding,
    GeometryRegistry,
    build_template_slot_map,
    deserialize_template_slot_map,
    serialize_template_slot_map,
)
from training_data.planar_488.atomic_sampling import build_atomic_training_cases


class AtomicGeometryTests(unittest.TestCase):
    def test_same_local_fault_pattern_cannot_change_output_slot(self):
        targets = SimpleNamespace(class_count=4, detector_count=3,
                                  supervised_classes=np.array([False, True, True, True]),
                                  packed_effects=np.array([[0], [1], [2], [4]], dtype=np.uint8))
        positions = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1]])
        geometry = np.zeros((2, 1, 1, 2), dtype=np.float32)
        registry = GeometryRegistry()
        embedding = AtomicEmbedding(targets, positions, geometry, registry, {}, radius=0)
        self.assertEqual(embedding.slot_count, 2)
        self.assertEqual(len(registry.conflicting_keys), 1)
        self.assertEqual(registry.examples[0]["first_slot"], 1)
        self.assertEqual(registry.examples[0]["second_slot"], 0)

    def test_complete_detector_support_must_fit_the_receptive_field(self):
        targets = SimpleNamespace(class_count=2, detector_count=2,
                                  supervised_classes=np.array([False, True]),
                                  packed_effects=np.array([[0], [3]], dtype=np.uint8))
        geometry = np.zeros((2, 1, 1, 14), dtype=np.float32)
        inside = np.array([[0, 0, 0, 0], [1, 0, 0, 12]])
        outside = np.array([[0, 0, 0, 0], [1, 0, 0, 13]])
        fitting = AtomicEmbedding(targets, inside, geometry, GeometryRegistry(), {}, radius=6)
        oversized = AtomicEmbedding(targets, outside, geometry, GeometryRegistry(), {}, radius=6)
        self.assertTrue(fitting.eligible[1])
        np.testing.assert_array_equal(fitting.marker_positions[1], [0, 0, 0, 6])
        self.assertFalse(oversized.eligible[1])

    def test_colored_slots_assign_one_global_slot_per_template_without_anchor_collisions(self):
        colored_cases = build_atomic_training_cases(3, 1, .01, embedding=ATOMIC_COLORED_EMBEDDING)
        template_to_slot = {}
        for case in colored_cases:
            self.assertEqual(case.embedding, ATOMIC_COLORED_EMBEDDING)
            seen_markers = set()
            for class_index, marker in zip(case.valid_class_indices, case.marker_positions):
                marker_tuple = tuple(int(coord) for coord in marker)
                self.assertNotIn(marker_tuple, seen_markers)
                seen_markers.add(marker_tuple)
                template = case.layout.templates[int(class_index)]
                slot = marker_tuple[0]
                if template in template_to_slot:
                    self.assertEqual(template_to_slot[template], slot)
                else:
                    template_to_slot[template] = slot
        self.assertGreater(len(template_to_slot), 0)

    def test_universal_template_slot_map_roundtrip_and_application(self):
        cases = build_atomic_training_cases(3, 1, .01, embedding=ATOMIC_COLORED_EMBEDDING)
        tmap, slots = build_template_slot_map([c.layout for c in cases])
        payload = serialize_template_slot_map(tmap, slot_count=slots)
        restored_map, restored_slots = deserialize_template_slot_map(payload)
        self.assertEqual(restored_slots, slots)
        self.assertEqual(restored_map, tmap)

        reapplied = build_atomic_training_cases(
            3, 1, .01, embedding=ATOMIC_COLORED_EMBEDDING,
            template_slot_map=restored_map, output_slots=restored_slots,
        )
        for orig, copy_case in zip(cases, reapplied):
            np.testing.assert_array_equal(orig.marker_positions, copy_case.marker_positions)


if __name__ == "__main__":
    unittest.main()
