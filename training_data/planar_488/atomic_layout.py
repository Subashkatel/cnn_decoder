"""Place whole-effect class predictions inside the CNN's receptive field."""

from collections import defaultdict
import hashlib

import numpy as np


ATOMIC_EMBEDDING = "atomic_detector_center_local_rank_v1"
ATOMIC_COLORED_EMBEDDING = "atomic_template_coloring_v1"
ATOMIC_EMBEDDINGS = (ATOMIC_EMBEDDING, ATOMIC_COLORED_EMBEDDING)


class GeometryRegistry:
    """Find identical local inputs that would require different output slots.

    One registry covers all memory bases and starting phases in a model's
    training setup. This checks single-fault slot consistency, not whether
    every multifault history can be identified from its detector events.
    """

    def __init__(self):
        self.first_slot = {}
        self.conflicting_keys = set()
        self.conflicting_occurrences = 0
        self.examples = []

    def observe(self, geometry_key, template, slot, context):
        """Compare a complete relative detector pattern in known local geometry."""
        key = (geometry_key, template)
        previous = self.first_slot.get(key)
        if previous is None:
            self.first_slot[key] = (slot, context)
            return
        previous_slot, previous_context = previous
        if previous_slot == slot:
            return
        self.conflicting_keys.add(key)
        self.conflicting_occurrences += 1
        if len(self.examples) < 8:
            self.examples.append({
                "first": previous_context,
                "second": context,
                "first_slot": previous_slot,
                "second_slot": slot,
                "relative_detector_pattern": template,
            })


def relative_detector_template(points, center):
    """Keep the detector channel and express time, row and column relative to an anchor."""
    relative = points.copy()
    relative[:, 1:] -= center
    point_rows = relative.tolist()
    relative_rows = [tuple(row) for row in point_rows]
    relative_rows.sort()
    return tuple(relative_rows)


class AtomicEmbedding:
    """Assign each eligible class one (channel, time, row, column) marker.

    A class is eligible only when its complete detector support fits within
    the receptive field. At each anchor, the output channels are sorted
    relative-pattern slots. They are not the native four Pauli/record heads.
    """

    name = ATOMIC_EMBEDDING

    def __init__(self, targets, detector_positions, base_inputs, registry, context, radius=6):
        self.radius = radius
        self.eligible = np.zeros(targets.class_count, dtype=bool)
        self.marker_positions = np.full((targets.class_count, 4), -1, dtype=np.int64)
        self.templates = {}
        self.maximum_support_span = 0
        classes_by_anchor = self._collect_local_templates(targets, detector_positions)
        self.slot_count = 0
        self._assign_output_slots(classes_by_anchor, base_inputs, registry, context)
        distinct_templates = set(self.templates.values())
        self.global_template_count = len(distinct_templates)

    def _collect_local_templates(self, targets, detector_positions):
        """Center each whole detector support without splitting its components."""
        classes_by_anchor = {}
        supervised_indices = np.flatnonzero(targets.supervised_classes)
        for class_index in supervised_indices:
            packed_effect = targets.packed_effects[class_index]
            effect_bits = np.unpackbits(
                packed_effect, count=targets.detector_count, bitorder="little",
            )
            detector_indices = np.flatnonzero(effect_bits)
            if len(detector_indices) == 0:
                continue
            points = detector_positions[detector_indices]
            time_and_space = points[:, 1:]
            minimum = time_and_space.min(axis=0)
            maximum = time_and_space.max(axis=0)
            spans = maximum - minimum
            span = int(np.max(spans))
            self.maximum_support_span = max(self.maximum_support_span, span)
            center = (minimum + maximum) // 2
            offsets = np.abs(time_and_space - center)
            if np.any(offsets > self.radius):
                continue
            template = relative_detector_template(points, center)
            center_coordinates = center.tolist()
            anchor = tuple(center_coordinates)
            class_index = int(class_index)
            self.templates[class_index] = template
            self.eligible[class_index] = True
            anchor_classes = classes_by_anchor.setdefault(anchor, [])
            anchor_classes.append(class_index)
        return classes_by_anchor

    def _assign_output_slots(self, classes_by_anchor, base_inputs, registry, context):
        """Use the same zero padding as the CNN for the known-geometry consistency check."""
        radius_padding = (self.radius, self.radius)
        padding = [(0, 0), radius_padding, radius_padding, radius_padding]
        padded_geometry = np.pad(base_inputs, padding)
        diameter = 2 * self.radius + 1
        for anchor, class_indices in classes_by_anchor.items():
            ordered_classes = sorted(class_indices, key=self.templates.__getitem__)
            self.slot_count = max(self.slot_count, len(ordered_classes))
            time, row, column = anchor
            patch = padded_geometry[
                :, time:time + diameter, row:row + diameter, column:column + diameter,
            ]
            contiguous_patch = np.ascontiguousarray(patch)
            patch_bytes = contiguous_patch.tobytes()
            geometry_digest = hashlib.sha256(patch_bytes)
            geometry_key = geometry_digest.hexdigest()
            for slot, class_index in enumerate(ordered_classes):
                self.marker_positions[class_index] = (slot, *anchor)
                marker_context = dict(context, anchor=anchor, class_index=class_index)
                template = self.templates[class_index]
                registry.observe(geometry_key, template, slot, marker_context)

    def report(self):
        """Describe target coverage and geometry without claiming learned decoding quality."""
        eligible_count = int(np.count_nonzero(self.eligible))
        return {
            "radius": self.radius,
            "eligible_classes": eligible_count,
            "maximum_classes_per_anchor": self.slot_count,
            "distinct_relative_templates": self.global_template_count,
            "maximum_detector_support_span": self.maximum_support_span,
        }


def assign_colored_slots(layouts):
    """Give each relative detector template one global output slot across all cases.

    Templates that share any (time, row, column) anchor in any case receive
    distinct slots via deterministic largest-degree-first graph coloring.
    """
    adjacency = defaultdict(set)
    all_templates = set()
    for layout in layouts:
        by_anchor = defaultdict(set)
        for class_index, template in layout.templates.items():
            anchor = tuple(int(coord) for coord in layout.marker_positions[class_index, 1:])
            by_anchor[anchor].add(template)
            all_templates.add(template)
        for templates in by_anchor.values():
            template_list = list(templates)
            for first in range(len(template_list)):
                template_a = template_list[first]
                for second in range(first + 1, len(template_list)):
                    template_b = template_list[second]
                    adjacency[template_a].add(template_b)
                    adjacency[template_b].add(template_a)
    ordered = sorted(all_templates, key=lambda tmpl: (-len(adjacency[tmpl]), tmpl))
    template_slot = {}
    for template in ordered:
        used = {template_slot[neighbor] for neighbor in adjacency[template] if neighbor in template_slot}
        slot = 0
        while slot in used:
            slot += 1
        template_slot[template] = slot
    slot_count = max(template_slot.values()) + 1 if template_slot else 0
    for layout in layouts:
        for class_index, template in layout.templates.items():
            layout.marker_positions[class_index, 0] = template_slot[template]
        layout.slot_count = slot_count
        layout.name = ATOMIC_COLORED_EMBEDDING
    return slot_count
