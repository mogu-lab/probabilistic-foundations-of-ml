build:
	HOST=127.0.0.1 TQDM_DISABLE=1 PYTHONWARNINGS="ignore:IProgress not found,ignore::FutureWarning" jupyter-book build --html --execute --strict

# Regenerates everything in the data directory (requires the solutions repos; see README)
.PHONY: data
data:
	python cs245-hw-solutions/cs245_data.py
	TQDM_DISABLE=1 python cs245-hw-solutions/pretrained.py
	python cs345-hw-solutions/cs345_data.py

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

# Shows the git status of this repo, and of every repo cloned inside of it
.PHONY: status
status:
	@$(foreach repo,. $(patsubst %/.git,%,$(wildcard */.git)),echo "=== $(notdir $(abspath $(repo))) ==="; git -C $(repo) -c color.status=always status --short --branch; echo;) true
