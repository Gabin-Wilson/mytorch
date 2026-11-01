PYTHON		?= python3
VENV		:= .venv
VPY		:= $(VENV)/bin/python
VENV_STAMP	:= $(VENV)/.installed

BINARIES	:= my_torch_analyzer my_torch_generator

all: $(BINARIES)

$(BINARIES): %: entrypoints/%.py
	cp $< $@
	chmod +x $@

clean:
	find . -path ./$(VENV) -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov

fclean: clean
	rm -f $(BINARIES)

re: fclean all

venv: $(VENV_STAMP)

$(VENV_STAMP): requirements.txt requirements-dev.txt
	$(PYTHON) -m venv $(VENV)
	$(VPY) -m pip install -r requirements-dev.txt
	touch $@

lint: $(VENV_STAMP)
	$(VPY) -m ruff check .
	$(VPY) -m ruff format --check .

test: $(VENV_STAMP)
	$(VPY) -m pytest

verify: lint
	$(VPY) -m pytest --cov

data: $(VENV_STAMP)
	$(VPY) -m tools.data.extract
	$(VPY) -m tools.data.split

check-dump:
	bash tools/check_dump.sh

.PHONY: all clean fclean re venv lint test verify data check-dump
