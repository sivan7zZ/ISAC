"""Run the v3.4.0 compression, rendering, and image evaluation pipeline."""
from pathlib import Path

import run_boundary_weighted_pipeline as pipeline


def main():
    original_commands = pipeline.commands
    trainer = Path(__file__).resolve().parent / 'scripts/compress.py'

    def commands(*args, **kwargs):
        arguments, output = original_commands(*args, **kwargs)
        return [trainer] + arguments[1:], output

    pipeline.commands = commands
    try:
        pipeline.main()
    finally:
        pipeline.commands = original_commands


if __name__ == '__main__':
    main()
