# Dev container image. Base pinned by its multi-arch index digest; the tag is a comment.

# mcr.microsoft.com/devcontainers/python:3-3.14-trixie
FROM mcr.microsoft.com/devcontainers/python:3-3.14-trixie@sha256:80dc8003934b4b734ae187a979a357a1985bf95e2ea2ec23ae39006679e5882f

# uv:0.13.9, same digest as backend/Dockerfile: bump both, plus backend/pyproject.toml.
# Only the binary is taken from this image: no curl | sh.
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv

# Mount point of the Claude config volume, owned by vscode. When the volume is first
# created, Docker copies this directory into it with its owner, so no sudo chown is needed.
RUN install -d -o vscode -g vscode /home/vscode/.claude