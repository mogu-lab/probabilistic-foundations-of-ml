# Probabilistic Foundations of Machine Learning


## License 

Probabilistic Foundations of Machine Learning (c) 2024 by [Yaniv Yacoby](https://yanivyacoby.github.io/) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/?ref=chooser-v1).


## Installation

1. Install `micromamba` with `brew`. Initialize the shell with: `micromamba shell init -s zsh`.

2. Create the environment:
   ```
   mm create -n book -c conda-forge python=3.14 -y
   pip install -r requirements.txt
   ```
3. Activate environment: `mm activate book` or run `pip install -U "jax[cpu]" numpyro chex scikit-learn pandas numpy matplotlib dill dominate pyyaml markdown Pillow jupyterlab "jupyter-book>=2" ipywidgets tqdm ipdb IProgress -c https://tk.deepnote.com/constraints3.14.txt`

**Note:** Only install packages with `pip`. Micromamba seems to store the local paths on the machine.


## Repository Layout

This repo assumes that the course repos below are cloned *inside* of it, so that scripts can directly import from one another. (They're listed in `.gitignore`, so they won't be committed here.)

* `cs245` and `cs345`: the course websites.
* `cs245-hw-solutions` and `cs345-hw-solutions`: the staff solutions (private). They also contain the code that generates all of the data in `data`, since it gives away answers to the homework:
  * `cs245-hw-solutions/cs245_data.py`: the data for CS 245.
  * `cs245-hw-solutions/pretrained.py`: the data and pre-trained models (the `.dill` files) for the model selection chapter.
  * `cs345-hw-solutions/cs345_data.py`: the data for CS 345.

The solutions repos are only needed to regenerate the data and the static plots (`make plots`). Building and deploying the book works without them.

* `make data` regenerates all of the data and pre-trained models in `data`. Everything is seeded, but new versions of `jax` may still generate different random numbers. If the data changes, re-run the homework solutions, and check that the text still matches the results.
* `make status` shows the git status of all of the repos at once.


## Building the Book

The book uses [Jupyter Book 2](https://jupyterbook.org), configured in `myst.yml`. It requires Node.js 22 or newer.

* `make build` runs all notebooks and writes the site to `_build/html`. It fails if any notebook crashes.
* `make serve` starts a live preview.
* When adding a page, add it to `toc` in `myst.yml`.


## Embedding Canva Figures

1. Make figure public for viewing
2. Get embed code and extract URL from it
3. Paste the following in markdown with the extracted URL:
```
<div class="canva-centered-embedding">
  <div class="canva-iframe-container">
    <iframe loading="lazy" class="canva-iframe"
      src="URL">
    </iframe>
  </div>
</div>
```
4. All figures are in [this directory](https://www.canva.com/folder/FAFIo00ejB4). 

## DeepNote Setup

1. Add student to workspace as editor
2. Ask student to duplicate homework project as private
3. Rename project "Homework N: FIRST-NAME LAST-NAME"
4. Click share, and invite instructor with edit access
5. To download a PDF version of your notebook, follow [these instructions](https://deepnote.com/docs/export-pdf)



## Docker

The `Dockerfile` makes the image that DeepNote projects run on. When changing the Python version, change it there, in the workflow files, and in the installation instructions above, and then regenerate the `.dill` files.

**Important:** the `.dill` files in `data` only load with the Python and jax versions that made them. Whenever either version changes, regenerate them with `python cs245-hw-solutions/pretrained.py` *and* rebuild the DeepNote image, so that the book and DeepNote always match.

1. After updating the `requirements.txt` file, run `make docker` to recreate the docker image.
2. Then, tag the new image with a new version number: e.g., `docker tag yanivyacoby/wellesley-cs345 yanivyacoby/wellesley-cs345:v0`.
3. Finally, push the tagged version: e.g. `docker push yanivyacoby/wellesley-cs345:v0`.
4. In DeepNote, switch one project to the new tag and run a homework from top to bottom before switching the rest.




## Additional Readings

Advanced Topics:
* [A Conceptual Introduction to Hamiltonian Monte Carlo](https://arxiv.org/pdf/1701.02434)


Ethics:
* [Predicted benefits, proven harms](https://thesociologicalreview.org/magazine/june-2023/artificial-intelligence/predicted-benefits-proven-harms/)


## Future Materials

* Geometry of Bayes' rule and law of total probability for continuous distributions
