RUN ?= .runs/october
UV = uv run --frozen
.PHONY: demo evaluate reproduce prepare labels train validate test walk higher tape

demo:
	sh deployment/stack/run.sh full up -d --build --wait

prepare labels train reproduce walk:
	$(UV) python -u reproduce.py $@ "$(DATASET)" "$(RUN)"

evaluate:
	$(UV) python -u audit_final.py "$(DATASET)"

validate:
	$(UV) python smoke.py
	$(UV) python -m pytest -q tests/test_parity.py tests/test_engine.py tests/test_secondary.py

test:
	$(UV) python -m pytest -q tests lab21 threshold_study check_mock.py

higher:
	$(UV) python higher.py "$(DATASET)"

tape:
	$(UV) python -m stack.tape "$(DATASET)" "$(TAPE)" --symbols ASTR,ZEC,BTW,WLFI,LAB,US --day 2026-10-25 --minutes 4320
