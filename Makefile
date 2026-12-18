#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = AI-DJ
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests
## Download Data from storage system
.PHONY: sync_data_down
sync_data_down:
	aws s3 sync s3://bucket-name/data/ \
		data/ 
	

## Upload Data to storage system
.PHONY: sync_data_up
sync_data_up:
	aws s3 sync data/ \
		s3://bucket-name/data 
	



## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	
	conda create --name $(PROJECT_NAME) python=$(PYTHON_VERSION) -y
	
	@echo ">>> conda env created. Activate with:\nconda activate $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################



#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

## ci: run exactly what .github/workflows/ci.yml runs, before every push
ci:
	python scripts/check_workflows.py
	ruff check src/ tests/ scripts/ dags/
	ruff format --check src/ tests/ scripts/
	ruff check --config djdata_package/pyproject.toml djdata_package/djdata/seam djdata_package/djdata/sources djdata_package/djdata/store djdata_package/djdata/pipeline.py djdata_package/tests
	ruff format --check --config djdata_package/pyproject.toml djdata_package/djdata/seam djdata_package/djdata/sources djdata_package/djdata/store djdata_package/djdata/pipeline.py djdata_package/tests
	pytest tests/ -q
	cd web/app && npm ci --silent && ./check.sh 380 > /dev/null
	cd djdata_package && if git diff --quiet origin/main HEAD -- . ; then pytest tests/ -q -m "not slow"; else pytest tests/ -q; fi

## What GitHub runs, in a clean copy of the last commit: no dataset, no caches, nothing uncommitted.
## Local data hid ten failures on 2026-12-17. Run this before every push.
.PHONY: ci-clean
ci-clean:
	rm -rf /tmp/aidj-ci && git worktree prune
	git worktree add -q --detach /tmp/aidj-ci HEAD
	$(MAKE) -C /tmp/aidj-ci ci; status=$$?; git worktree remove --force /tmp/aidj-ci; exit $$status
