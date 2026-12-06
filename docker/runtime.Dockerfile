# Minimal runtime for "host venv in container" runs: the engine and all its
# Python packages come from the host venv, mounted read-write at the same
# path; this image only supplies the interpreter and the compiler Triton
# uses at run time. The NVIDIA Container Toolkit injects the driver.
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-dev build-essential ca-certificates \
 && rm -rf /var/lib/apt/lists/*
