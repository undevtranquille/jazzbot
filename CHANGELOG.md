# Changelog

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
