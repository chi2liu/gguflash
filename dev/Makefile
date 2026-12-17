# Developer targets. Run from the repository root:  make -f dev/Makefile <target>
PY ?= python3
.PHONY: test-install lint similarity gate

# launcher helper unit tests (no GPU)
test-install:
	$(PY) -m unittest discover -s dev/tests/install -t .

# syntax-check every Python and shell file
lint:
	$(PY) -m compileall -q server install dev
	for f in $$(git ls-files '*.sh'); do bash -n $$f || exit 1; done

# mechanical similarity scan: make -f dev/Makefile similarity OTHER=/path/to/other/runtime
similarity:
	$(PY) dev/tools/similarity_scan.py runtime $(OTHER)

# regression gate, see docs/validate.md (needs GF_DATA, GF_NEW, GF_REF8/27/36)
gate:
	dev/tests/engine/regress.sh eq
