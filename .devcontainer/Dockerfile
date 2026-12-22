FROM node:22

ARG TZ
ENV TZ="$TZ"

ARG CLAUDE_CODE_VERSION=latest

# Install basic development tools and iptables/ipset
RUN apt-get update && apt-get install -y --no-install-recommends \
  less \
  git \
  procps \
  sudo \
  fzf \
  zsh \
  man-db \
  unzip \
  gnupg2 \
  gh \
  iptables \
  ipset \
  iproute2 \
  dnsutils \
  aggregate \
  jq \
  nano \
  vim \
  build-essential \
  pkg-config \
  libffi-dev \
  && apt-get clean && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# LaTeX toolchain (tex/overview, tex/psychology-methods) + PDF tools
# ---------------------------------------------------------------------------
# texlive-publishers: the apa7 class; texlive-bibtex-extra + biber: biblatex-apa;
# texlive-latex-extra: tcolorbox, listings, appendix, cleveref, ...;
# texlive-fonts-recommended: mathptmx (Times); lmodern: loaded by apa7.
# latexmk runs the pdflatex/biber/pdflatex cycle, chktex lints the source, and
# poppler-utils (pdftotext, pdftoppm) reads compiled papers and reference PDFs
# as text or page images.
RUN apt-get update && apt-get install -y --no-install-recommends \
  texlive-latex-base \
  texlive-latex-recommended \
  texlive-latex-extra \
  texlive-fonts-recommended \
  lmodern \
  texlive-publishers \
  texlive-bibtex-extra \
  texlive-science \
  biber \
  latexmk \
  chktex \
  poppler-utils \
  && apt-get clean && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Python 3.14.4 toolchain + pinned CPU dependencies (requirements.txt)
# ---------------------------------------------------------------------------
# Debian bookworm's apt only ships Python 3.11, so provision Python 3.14.4 with
# uv (a fast, self-contained installer; copied straight from its published
# image) and build the project virtualenv from it. build-essential/pkg-config/
# libffi-dev cover any packages that fall back to a source build. Deps are baked
# into the image at build time, which has unrestricted network — the runtime
# firewall (init-firewall.sh, postStart) would otherwise block PyPI.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python
ENV VIRTUAL_ENV=/opt/venv
RUN uv python install 3.14.4 && \
  uv venv --python 3.14.4 "$VIRTUAL_ENV" && \
  chown -R node:node "$VIRTUAL_ENV" /opt/python
# Put the venv first on PATH so `python`/`pip` resolve to Python 3.14.4 for every user.
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# requirements.txt lives at the repo root; devcontainer.json sets the build
# context to ".." so it is in scope here.
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --python "$VIRTUAL_ENV/bin/python" -r /tmp/requirements.txt

# Ensure default node user has access to /usr/local/share
RUN mkdir -p /usr/local/share/npm-global && \
  chown -R node:node /usr/local/share

ARG USERNAME=node

# Persist bash history.
RUN SNIPPET="export PROMPT_COMMAND='history -a' && export HISTFILE=/commandhistory/.bash_history" \
  && mkdir /commandhistory \
  && touch /commandhistory/.bash_history \
  && chown -R $USERNAME /commandhistory

# Set `DEVCONTAINER` environment variable to help with orientation
ENV DEVCONTAINER=true

# Create workspace and config directories and set permissions
RUN mkdir -p /workspace /home/node/.claude && \
  chown -R node:node /workspace /home/node/.claude

WORKDIR /workspace

ARG GIT_DELTA_VERSION=0.18.2
RUN ARCH=$(dpkg --print-architecture) && \
  wget "https://github.com/dandavison/delta/releases/download/${GIT_DELTA_VERSION}/git-delta_${GIT_DELTA_VERSION}_${ARCH}.deb" && \
  sudo dpkg -i "git-delta_${GIT_DELTA_VERSION}_${ARCH}.deb" && \
  rm "git-delta_${GIT_DELTA_VERSION}_${ARCH}.deb"

# Set up non-root user
USER node

# Install global packages
ENV NPM_CONFIG_PREFIX=/usr/local/share/npm-global
ENV PATH=$PATH:/usr/local/share/npm-global/bin

# Set the default shell to zsh rather than sh
ENV SHELL=/bin/zsh

# Set the default editor and visual
ENV EDITOR=nano
ENV VISUAL=nano

# Default powerline10k theme
ARG ZSH_IN_DOCKER_VERSION=1.2.0
RUN sh -c "$(wget -O- https://github.com/deluan/zsh-in-docker/releases/download/v${ZSH_IN_DOCKER_VERSION}/zsh-in-docker.sh)" -- \
  -p git \
  -p fzf \
  -a "source /usr/share/doc/fzf/examples/key-bindings.zsh" \
  -a "source /usr/share/doc/fzf/examples/completion.zsh" \
  -a "export PROMPT_COMMAND='history -a' && export HISTFILE=/commandhistory/.bash_history" \
  -x

# Install Claude. `claude --version` fails the build if the platform-native
# binary (an optional npm dependency) was not downloaded, instead of leaving a
# `claude` command that only prints "native binary not installed".
RUN npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} && \
  claude --version


# Copy and set up firewall script (path is relative to the build context, which
# devcontainer.json sets to the repo root ".." so requirements.txt is in scope)
COPY .devcontainer/init-firewall.sh /usr/local/bin/
USER root
RUN chmod +x /usr/local/bin/init-firewall.sh && \
  echo "node ALL=(root) NOPASSWD: /usr/local/bin/init-firewall.sh" > /etc/sudoers.d/node-firewall && \
  chmod 0440 /etc/sudoers.d/node-firewall
USER node
