"""make eval: send each question of a CSV to the API, one new conversation each.

Runs in the dev container (started from the host by `make eval`), against the web chat's
Vite proxy, which `make run-web` with API_PROXY_TARGET points at the local stack's API
and its real LLM. Standard library only. No output file: each turn is traced in Phoenix.
The limits are constants, on purpose: no flag or variable can raise them.

    python3 scripts/eval.py [CSV]    # CSV relative to the repository root
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Relative CSV paths resolve here, not against the working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
# A CSV, one question per row in INPUT_COLUMN; other columns are ignored.
DEFAULT_DATASET = ".data/eval/questions.csv"
# The name Phoenix's dataset CSV export gives the question column.
INPUT_COLUMN = "input.input"
MAX_REQUESTS = 60  # chat requests per run: more questions than this refuses the run
RATE_PER_MIN = 10  # chat requests per minute, at most
# The Vite dev server (make run-web): it forwards /v1 to the API, as for the browser.
API_URL = "http://127.0.0.1:5173"
TIMEOUT = 180  # seconds per question: one question may take several LLM calls


def post(path: str, body: dict[str, Any] | None, token: str | None = None) -> Any:
    """POST JSON, return the decoded body; raise HTTPError on a non-2xx status."""
    request = urllib.request.Request(
        API_URL + path,
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def read_questions(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if INPUT_COLUMN not in (reader.fieldnames or []):
            sys.exit(f"make eval: {path} has no '{INPUT_COLUMN}' column")
        return [q for row in reader if (q := (row[INPUT_COLUMN] or "").strip())]


def main() -> int:
    if len(sys.argv) > 2:
        sys.exit("usage: eval.py [CSV]")
    name = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_DATASET
    # An absolute path stays as given: joining it to REPO_ROOT returns it unchanged.
    dataset = REPO_ROOT / name
    if not dataset.is_file():
        sys.exit(f"make eval: {name} not found")
    questions = read_questions(dataset)
    if not questions:
        sys.exit(f"make eval: {name} has no question")
    if len(questions) > MAX_REQUESTS:
        sys.exit(
            f"make eval: {len(questions)} questions > MAX_REQUESTS ({MAX_REQUESTS})"
        )

    minutes = (len(questions) - 1) / RATE_PER_MIN
    print(f"{len(questions)} questions from {name}: {len(questions)} chat requests,")
    print(f"each up to 5 LLM calls; at least {minutes:.1f} min at {RATE_PER_MIN}/min.")
    try:
        confirmed = input("Run? [y/N] ").strip().lower() == "y"
    except EOFError:
        confirmed = False
    if not confirmed:
        print("Cancelled: no request sent.")
        return 0

    try:
        token = post("/v1/auth/token", None)["access_token"]
    except OSError as exc:  # HTTPError and URLError included
        sys.exit(
            f"make eval: no guest token from {API_URL} ({type(exc).__name__}): "
            "is make run-web up?"
        )

    sent, errors, stopped = 0, [], ""
    for number, question in enumerate(questions, start=1):
        if sent:
            time.sleep(60 / RATE_PER_MIN)
        sent += 1
        try:
            # No conversation_id: the API starts a new conversation.
            post("/v1/chat", {"message": question}, token)
            print(f"{number}/{len(questions)} ok")
        except urllib.error.HTTPError as exc:
            # The status only: an error body is never printed.
            errors.append(f"question {number}: HTTP {exc.code}")
            print(f"{number}/{len(questions)} HTTP {exc.code}")
            # Rate limited (a provider 429 reaches us as a 503): stop at once.
            if exc.code in (429, 503):
                stopped = f"HTTP {exc.code}"
                break
        except (OSError, ValueError) as exc:
            # Connection refused, timeout, or a body that is not JSON: the API or the
            # proxy is not answering as expected, so stop rather than retry blindly.
            errors.append(f"question {number}: {type(exc).__name__}")
            print(f"{number}/{len(questions)} {type(exc).__name__}")
            stopped = type(exc).__name__
            break

    print(f"\nSent: {sent}/{len(questions)}  Errors: {len(errors)}")
    for error in errors:
        print(f"  {error}")
    if stopped:
        print(f"Stopped on {stopped}.")
    print("Results: the traces in Phoenix, http://localhost:6006")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
