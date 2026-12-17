# Contributing

First read the overall project contributing guidelines. These are all
included in the qiskit documentation:

https://github.com/Qiskit/qiskit/blob/main/CONTRIBUTING.md

## Contributing to Qiskit IonQ Provider

### Getting started

All contributions are welcome.

If you've noticed a bug or have a feature request, we encourage to open an issue in [this repo's issues tracker](https://github.com/qiskit-community/qiskit-ionq/issues), whether or not you plan to address it yourself.

If you intend to contribute code, please still start the contribution process by opening a new issue or making a comment on an existing issue briefly explaining what you intend to address and how. This helps us understand your intent/approach and provide support and commentary before you take the time to actually write code, and ensures multiple people aren't accidentally working on the same thing.


### Setup

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pip install tox pre-commit
pre-commit install
```

`pip install -e ".[test]"` installs the runtime dependencies from
`requirements.txt` and the test dependencies from `requirements-test.txt`.

### Running the tests

This package uses [pytest](https://docs.pytest.org/en/stable/).

```bash
pytest                      # whole suite
pytest test/ionq_job        # one directory
pytest -k aggregation       # by name
tox -e py313                # isolated env, with the coverage gate CI uses
```

### Lint and formatting

There are two separate checks, and CI runs both.

**pre-commit** (ruff, ruff-format, mypy, zizmor, and basic file hygiene). If
you ran `pre-commit install`, this runs on every commit; to run it by hand:

```bash
pre-commit run --all-files
```

**pylint and license headers:**

```bash
tox -e lint
```

This runs pylint on `qiskit_ionq/` and `test/` with `.pylintrc`, then
`tools/verify_headers.py`. Every `.py` file under `qiskit_ionq/` and `test/`
must start with the IBM + IonQ Apache license header; copy it from any
existing file.

### Building the docs

The user docs are Sphinx (`.rst`) in `docs/`, with the API reference in
`docs/apidocs/`.

```bash
tox -e docs                 # or: pip install -r requirements-docs.txt && make html
open build/html/index.html
```

When you add public API, add it to the matching page in `docs/apidocs/` so it
shows up in the reference. On pull requests, CI uploads the built site as the
`html_docs` artifact so reviewers can look at it.

### Making a pull request

When you're ready to make a pull request, please make sure the following is true:

1. The code matches the project's code style: `pre-commit run --all-files` and `tox -e lint` pass
2. The documentation, _including any docstrings for changed methods_, has been updated
3. If appropriate for your change, that new tests have been added to address any new functionality, or that existing tests have been updated as appropriate
4. All of the tests (new and old) still pass!
5. You have added notes in the pull request that explains what has changed and links to the relevant issues in the issues tracker

## Releasing (maintainers)

Releases are published to [PyPI](https://pypi.org/project/qiskit-ionq/) and
the [docs site](https://qiskit-community.github.io/qiskit-ionq/) by GitHub
Actions. You need permission to create releases on
`qiskit-community/qiskit-ionq`; you don't need PyPI credentials.

1. **Bump the version.** Change `VERSION_INFO` in
   [`qiskit_ionq/version.py`](qiskit_ionq/version.py), the only place the
   version is set.
2. **Draft a GitHub release** on the
   [releases page](https://github.com/qiskit-community/qiskit-ionq/releases),
3. **Publish it.** The tag push starts the `release` workflow, which builds and uploads to PyPI, `Docs Publish` workflow, which deploys the docs to `gh-pages`.
4. **Check it.** In a fresh environment, `pip install qiskit-ionq==X.Y.Z` and check that `qiskit_ionq.__version__` is `X.Y.Z`.

Watch out for:

- **Any tag push publishes.** Both workflows run on every tag, so don't push
  scratch tags to this repo.
- **PyPI never accepts the same version twice**, even after it's deleted. If
  a broken release gets out, yank it on PyPI and release the next patch
  version.
- **Publishing is tied to `.github/workflows/release.yml`.** PyPI trusts that
  exact workflow file, so renaming or moving it breaks publishing until the
  PyPI project settings are updated.
