"""JazzBot backend.

Layout: one package per domain (api, agent, charts, rag, llm), shared modules at the root
(config, db, traces), and main.py wiring them together.

Import rules:
- Imports go one way: api -> agent -> charts or rag -> db. main.py may import anything.
- llm is used by agent; api imports only its message and error types.
- charts and rag never import agent or api; agent never imports fastapi.
- SQL lives only in charts, rag and the db.py probe, never in api or agent.
- A tool in agent/tools only glues: validated input -> charts or rag -> output, with no
  rule and no SQL of its own.
"""
