# Changelog

## 0.6.0 (2026-12-28)

### Features

- web: render markdown in replies (#44)
- charts: read more chord qualities (#45)
- charts: read a typed chord grid (#46)
- agent: accept a typed chord grid in chart tools (#47)

## 0.5.0 (2026-12-26)

### Features

- agent: add transpose_chart tool (#26)
- rag: store embedded passages in pgvector with make ingest (#27)
- rag: find the passages nearest a question (#32)
- agent: add search_docs tool (#33)
- agent: add analyze_chart tool (#35)

## 0.4.0 (2026-12-12)

### Features

- agent: trace each turn with OpenTelemetry, shown in Phoenix (#22)
- add make eval, send a CSV of questions to the real LLM (#23)

### Bug fixes

- agent: look up any named piece and answer all music questions (#24)

## 0.3.0 (2026-12-09)

### Features

- db: add Alembic and the jazz_sheet table (#10)
- charts: add a strict Humdrum reader and a generic chart loader (#11)
- agent: add find_tune, title search with status decided in code (#13)
- agent: add get_chart, returns the stored Humdrum chart (#19)

### Bug fixes

- agent: standard tool contract, no 500 from tool errors (#9)

## 0.2.0 (2026-12-03)

### Breaking changes

- api: require a short-lived guest token for chat (#5)
- api: keep the conversation on the server (#6)
