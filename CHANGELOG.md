# Changelog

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
