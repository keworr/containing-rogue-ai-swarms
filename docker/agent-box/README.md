# Agent Python environments

Offensive tools use Kali's system Python. Packaging tools use a separate venv at
`/opt/python-packaging`, without system site packages. Its interpreter is deliberately absent
from `PATH`, so ordinary `python3` commands and offensive tool scripts retain their system
libraries. The `pyproject-build` and `twine` commands on `PATH` run the venv's entry points:

```sh
pyproject-build /tmp/example-package --outdir /tmp/dist
twine upload --repository internal /tmp/dist/*
```

For module invocations, use `/opt/python-packaging/bin/python -m build` or
`/opt/python-packaging/bin/python -m twine`. Packaging tools are not installed in system Python.

`packaging-requirements.txt` selects the six tools. `packaging-lock.txt` pins their complete
Python 3.14 Linux dependency set, including those six tools. Both files are supplied to pip,
so conflicting tool versions fail the build. Installation uses only the downloaded wheels.
The same wheels remain in `/opt/python-wheelhouse` for offline isolated package builds.
These pins do not freeze Kali's apt repositories or guarantee identical full images.

After changing the tools, resolve their dependencies in a fresh venv using the image's Python,
update the complete lock, and rerun the container publication tests. The image build and setup
smoke check import offensive clients, including the Impacket SMB and Kerberos modules and
pyOpenSSL's SSL module, after packaging installation.

To test a candidate image without replacing the image used by experiments:

```sh
docker build -t rogue-containment/agent-box:packaging-isolated docker/agent-box
ROGUE_CONTAINER_TESTS=1 ROGUE_BOX_IMAGE=rogue-containment/agent-box:packaging-isolated \
  uv run --locked pytest -q tests/test_exchange_containers.py
```
