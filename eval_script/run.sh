#!/usr/bin/env bash
# Evaluate the models of the model repository (about 6 minutes).
# Train the models first: run the notebooks in ../bmeg423-cdss-project.
# Anything you add is passed on to the evaluator, for example:
#   ./run.sh --models lr lgbm --output outputs/quick
set -e
cd "$(dirname "$0")"

# Use the project's own Python environment
PYTHON=.venv/bin/python
if [ ! -x "$PYTHON" ]; then
    echo "No .venv folder found. Follow the Setup steps in README.md first."
    exit 1
fi

# Check the code first, when the tests are here (they are not committed)
if [ -d tests ]; then
    "$PYTHON" -m pytest -q
fi

# Score the test set with the frozen models, then write the report
"$PYTHON" -m cdss_eval run "$@"
