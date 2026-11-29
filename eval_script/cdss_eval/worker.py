#!/usr/bin/env python
# Runs one exported model in its own process. On a Mac, LightGBM and TabPFN crash when they
# are loaded into the same process, so every model gets a separate one.
import argparse, json
from .runner import run_model_worker

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir')
    parser.add_argument('--model')
    parser.add_argument('--describe-export')
    parser.add_argument('--source-dir')
    arguments = parser.parse_args()
    if arguments.describe_export:
        # Only report what a frozen export says about itself, as one line of JSON
        from .scoring import describe_export
        print(json.dumps(describe_export(arguments.describe_export, arguments.source_dir)))
    else:
        run_model_worker(arguments.run_dir, arguments.model)
