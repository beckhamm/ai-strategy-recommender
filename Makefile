.PHONY: install train app test lint
PY ?= python
install:
	$(PY) -m pip install -r requirements.txt
train:
	PYTHONPATH=src $(PY) -m aistrategy.train
app:
	streamlit run app/streamlit_app.py
test:
	PYTHONPATH=src $(PY) -m pytest -q
lint:
	ruff check .
