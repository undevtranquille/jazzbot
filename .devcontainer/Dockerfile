# Dev container image. Base pinned by its multi-arch index digest; the tag is a comment.

# mcr.microsoft.com/devcontainers/python:3-3.14-trixie
FROM mcr.microsoft.com/devcontainers/python:3.15-trixie@sha256:6e261c4a01a94ab86485a6b9d08083c3e968ea51440c0c24b6efaa771c33312d

# uv:0.13.9, same digest as backend/Dockerfile: bump both, plus backend/pyproject.toml.
# Only the binary is taken from this image: no curl | sh.
COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /usr/local/bin/uv

# Mount point of the Claude config volume, owned by vscode. When the volume is first
# created, Docker copies this directory into it with its owner, so no sudo chown is needed.
RUN install -d -o vscode -g vscode /home/vscode/.claude