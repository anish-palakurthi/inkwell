# Contributing

No hardware is required. The suite drives a simulated pen that emits the same
protocol frames as the device.

```
python -m pip install -e '.[dev]'
pytest
ruff check inkwell tests
```

Coverage is collected by default (`pytest-cov` is in the `dev` extra). Injection
backends are omitted from the coverage report: they need a real windowing
system and are tested by construction, not by the simulator.

Please keep a change to one stage of the pipeline where you can. The stages
are written so a reconstruction bug does not have to be hunted through the
decoder. Prefer a test that replays a session under `tests/fixtures/` (or a
new simulator recording) over one that asserts on an intermediate array.
Hardware captures belong in `captures/`, which is not committed.

Open a pull request against `main`. The CI matrix is Python 3.10, 3.11, and
3.12.
