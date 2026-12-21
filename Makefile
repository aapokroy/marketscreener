RUN ?= .runs/october
LIVE_RUN ?= .runs/live
MINUTES ?= 1440
UV = uv run --frozen
.PHONY: demo evaluate reproduce prepare labels train validate test walk higher tape decision live

demo:
	sh deployment/stack/run.sh full up -d --build --wait

prepare labels train reproduce walk:
	$(UV) python -u reproduce.py $@ "$(DATASET)" "$(RUN)"

evaluate:
	$(UV) python -u audit_final.py "$(DATASET)"

validate:
	$(UV) python smoke.py
	$(UV) python -m pytest -q tests/test_parity.py tests/test_engine.py

test:
	$(UV) python -m pytest -q tests check_mock.py check_period.py loadtest/check_windows.py

higher:
	$(UV) python higher.py "$(DATASET)"

tape:
	$(UV) python -m stack.tape "$(DATASET)" "$(TAPE)" --symbols ASTR,ZEC,BTW,WLFI,LAB,US --day 2026-10-25 --minutes 4320

decision:
	$(UV) python -u decision_study.py "$(DATASET)" "$(RUN)"

live:
	$(UV) python -m stack.live "$(LIVE_RUN)" --minutes "$(MINUTES)"
	$(UV) python -m stack.live_report "$(LIVE_RUN)"
