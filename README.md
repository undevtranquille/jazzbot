# JazzBot

[![ci](https://github.com/undevtranquille/jazzbot/actions/workflows/ci.yml/badge.svg)](https://github.com/undevtranquille/jazzbot/actions/workflows/ci.yml)

JazzBot is a jazz coach powered by an AI agent. It aims to answer questions on theory,
harmony and analysis, and to suggest ways to practise and improvise, for beginners and
advanced players alike, by combining grounded musical knowledge, deterministic analysis and
generative AI.

It is a work in progress. Today the agent chats through a web interface. Its tools look up a
tune, read and transpose its chord chart, analyze its harmony with the
[tonal](https://github.com/tonaljs/tonal) library, and search loaded jazz documents for
passages it cites (RAG).

## Quick start

You need Docker with Compose 2.20+ and VS Code with the Dev Containers extension. On
Windows, clone inside WSL. Open the repository in VS Code and choose "Reopen in Container":
dependencies install on create.

```sh
make migrate   # create or update the database schema
make run       # API on http://localhost:8000/docs, mock LLM
make run-web   # in a second terminal: web chat on http://localhost:5173
```

The mock answers `mock: <your question>`: no key, no network. Run `make` to list every target.
To chat with the real LLM: `make up` on the host, then `API_PROXY_TARGET=http://host.docker.internal:8080 make run-web` in the dev container.
`make up` applies the database migrations with a one-shot `migrate` service, then starts the API; the database is kept across `make down` and `make up`.
`make up` also starts Phoenix: the traces of each turn are on http://localhost:6006.
To start again from an empty database after a serious bug: `docker compose down --volumes && make up`. This **deletes all data** in the stack's database.

## Charts

Charts are Humdrum `**jazz` files, kept outside the repository in `.data/`, one folder per
source (a `source.toml` and the `.jazz` files).

```sh
make load-dry   # validate everything, no database (dev container)
make load       # write the charts into the database (host, after `make up`)
```

The reader is strict: a file that breaks the notation is refused with its line and reason.
The notation is specified in [`backend/src/jazzbot/charts/humdrum.py`](backend/src/jazzbot/charts/humdrum.py).

## Passages for retrieval

Chunked passages are kept outside the repository in `.data/rag/`, one folder per source
(`source.toml` and `chunks.jsonl`; contract in [`rag/ingest.py`](backend/src/jazzbot/rag/ingest.py)).
`make ingest-dry` validates them (dev container); `make ingest` embeds and stores them (host,
after `make up`). Embeddings come from any OpenAI-compatible `/embeddings` server
(`EMBED_BASE_URL`, `EMBED_MODEL`; default: a local Ollama with `bge-m3`). A rerun skips a source
whose file and model are unchanged. The `search_docs` tool embeds each query with the same
server and model.

## Configuration

The LLM is any provider with an OpenAI-compatible API, Groq by default. A profile in
`backend/config/llm.toml` sets its base URL, model, options and key file: changing provider
is a configuration change, not a code change. One variable, `JAZZBOT_LLM_PROFILE`, selects
the profile. Secrets are mounted files, never environment variables, except CI's throwaway
database password.

|  | Dev container | CI | Local stack |
| --- | --- | --- | --- |
| LLM profile | `test` (set by `make run` and the test suite) | `test` (workflow environment) | `dev` (`compose.yml`) |
| LLM | mock | mock | real (Groq by default) |
| Database password | dummy password, local database only (tracked) | dummy `DB_PASSWORD` variable, throwaway PostgreSQL service | `$JAZZBOT_SECRETS_DIR/db_password`, as a compose secret |
| LLM API key | none | none | `$JAZZBOT_SECRETS_DIR/llm_api_key`, as a compose secret |
| How to run | `make migrate`, `make run`, `make run-web`, `make check`, `make test-integration` | each pull request and push to `main`: `make check`, `make migrate`, `make test-integration` | on the host: `make up`, `make load`, `make ingest`, `make smoke`, `make down` |

A `prod` profile also exists, with the same mechanism, and keeps message text out of the logs.

## Privacy

The API keeps one conversation per guest, in memory only: it is erased after an hour without
activity (at the next request), when the guest deletes it or starts another, when newer
conversations need the room, or when the server restarts. No account is needed. Message text
appears in logs and traces only with the local profiles (test and dev); the prod profile keeps it out. Messages
are sent to a third-party LLM provider to generate answers. Search queries are sent to the
embedding server (a local Ollama by default).

## Contributing

- Pull request titles follow Conventional Commits: each becomes its squash commit.
- Pull requests are squash-merged only.
- `make check` must be green before you push.

## License

MIT, see [LICENSE](LICENSE).
