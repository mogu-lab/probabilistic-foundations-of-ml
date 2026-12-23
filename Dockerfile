# The image students' DeepNote projects run on. Build it with `make docker`.
# Use the same Python version as the book: the .dill files only load on the version that made them.
FROM docker.io/deepnote/python:3.14

# Copied from this repo, so that changing requirements.txt always triggers a fresh install
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# DeepNote supplies its own versions of these, and ours would load ahead of them
RUN pip uninstall -y ipykernel jupyter_server jupyter_server_terminals
