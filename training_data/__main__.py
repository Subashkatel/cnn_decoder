"""Command interface for exporting one inspectable planar 4.8.8 training case."""

import argparse
import json
from pathlib import Path

from training_data.paths import EXAMPLES_ROOT
from training_data.planar_488.atomic_dataset import generate_atomic_dataset
from training_data.planar_488.generator import generate_dataset
from training_data.planar_488.label_protocol import DEFAULT_TARGET_PROTOCOL, SCHEMA_BY_PROTOCOL
from training_data.planar_488.native_dataset import generate_native_dataset
from training_data.planar_488.native_protocol import NATIVE_TARGET_SCHEMAS


def add_case_arguments(parser, default_output):
    """Share physical-case flags while keeping target protocols explicit per command."""
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--basis", choices=["X", "Z"], default="Z")
    parser.add_argument("--start-phase", type=int, choices=[0, 1], default=0)
    parser.add_argument("--shots", type=int, default=32)
    parser.add_argument("--p", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--output", type=Path, default=default_output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    training_parser = subcommands.add_parser(
        "noah-training", help="Generate verified 4.8.8 local targets and model tensors",
    )
    training_output = EXAMPLES_ROOT / "planar_488_training"
    add_case_arguments(training_parser, training_output)
    training_parser.add_argument("--target-protocol", choices=tuple(SCHEMA_BY_PROTOCOL),
                                 default=DEFAULT_TARGET_PROTOCOL)
    native_parser = subcommands.add_parser(
        "native-training", help="Export current nine-input native training tensors and physical labels",
    )
    native_output = EXAMPLES_ROOT / "planar_488_native"
    add_case_arguments(native_parser, native_output)
    native_parser.add_argument("--target-protocol", choices=tuple(NATIVE_TARGET_SCHEMAS),
                               default="whole_fault")
    atomic_parser = subcommands.add_parser(
        "atomic-training", help="Export nine-input tensors and complete fault-class correction targets",
    )
    add_case_arguments(atomic_parser, EXAMPLES_ROOT / "planar_488_atomic")
    atomic_parser.set_defaults(rounds=1, p=.003)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    generators = {
        "noah-training": generate_dataset,
        "native-training": generate_native_dataset,
        "atomic-training": generate_atomic_dataset,
    }
    export_dataset = generators[arguments.command]
    parameters = {
        "distance": arguments.distance,
        "rounds": arguments.rounds,
        "basis": arguments.basis,
        "start_phase": arguments.start_phase,
        "probability": arguments.p,
        "shots": arguments.shots,
        "seed": arguments.seed,
        "output": arguments.output,
    }
    if hasattr(arguments, "target_protocol"):
        parameters["target_protocol"] = arguments.target_protocol
    try:
        report = export_dataset(**parameters)
    except (ValueError, FileExistsError) as error:
        error_message = str(error)
        parser.error(error_message)
    report_json = json.dumps(report, indent=2)
    print(report_json)


if __name__ == "__main__":
    main()
