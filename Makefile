build:
	HOST=127.0.0.1 TQDM_DISABLE=1 PYTHONWARNINGS="ignore:IProgress not found,ignore::FutureWarning" jupyter-book build --html --execute --strict

plots:
	python static_plots.py

clean:
	rm -rf _build && rm -rf __pycache__

env:
	pip list --format=freeze > requirements.txt # pip freeze > requirements.txt

docker:
	docker build . --platform linux/amd64 -t yanivyacoby/wellesley-cs345

serve:
	jupyter-book start --execute
