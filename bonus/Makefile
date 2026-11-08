ROOT		:= $(abspath ..)
PYTHON		?= $(ROOT)/.venv/bin/python
NODE		?= node
HOST		?= 127.0.0.1
PORT		?= 8000
PARITY_FILE	?= $(ROOT)/bonus/tests/.parity.json

all: figures

figures: progression mistakes

progression:
	cd $(ROOT) && $(PYTHON) -m bonus.visuals.progression

mistakes:
	cd $(ROOT) && $(PYTHON) -m bonus.visuals.mistakes

serve:
	@echo "Demo: http://$(HOST):$(PORT)/bonus/web/"
	cd $(ROOT) && $(PYTHON) -m http.server $(PORT) --bind $(HOST)

test:
	$(MAKE) -C $(ROOT) my_torch_analyzer
	cd $(ROOT) && $(PYTHON) -m pytest bonus/tests
	cd $(ROOT) && $(PYTHON) -m bonus.visuals.parity $(PARITY_FILE)
	cd $(ROOT) && PARITY_FILE=$(PARITY_FILE) $(NODE) --test "bonus/tests/*.test.mjs"

lint:
	cd $(ROOT) && $(PYTHON) -m ruff check bonus
	cd $(ROOT) && $(PYTHON) -m ruff format --check bonus

clean:
	rm -f $(PARITY_FILE)

.PHONY: all figures progression mistakes serve test lint clean
