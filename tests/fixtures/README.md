`example_launch.sh` is a generic example of a model launch script, written for the tests only. Its model names, file names and paths are invented.
It is the reference the importer and the node must match: `tests/test_parity_flux_model.py` runs it with a fake `docker` and compares the commands with the ones the node builds.
