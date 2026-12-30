# job-matcher-py

A service that turns the text of a job vacancy into structured data with Claude, using Pydantic and the Anthropic
SDK's native structured output.

It is a Python port of the parser from [job-matcher](https://github.com/Mangamaunu/job-matcher), which is written in
Java with Spring AI. The prompts, validation rules, retry, error statuses and eval dataset are the same, so the two
versions can be [compared](#comparison-with-the-spring-ai-version).

## How it works

- **Structured output.** The JSON schema of the answer is generated from the [`Vacancy`](src/job_matcher/vacancy.py)
  Pydantic model and goes to the API in `output_config.format`.
- **Validation and one retry.** Each answer is validated with the same model. If it fails, Claude gets its answer back
  with the list of errors and one chance to fix them. If the second answer fails too, the service returns 422.
- **Raw answers.** The parser calls `messages.create()` and validates the text itself. `messages.parse()` is shorter,
  but it raises on an invalid answer and loses the text, which the retry has to quote.
- **Stop reasons.** Only a finished answer is accepted. One cut off at the token limit gets the retry; a refusal
  doesn't.
- **Time limit.** One limit covers the whole request, both attempts included. When it passes, the HTTP call to
  Anthropic is cancelled.

| Module                                      | Content                                           |
|---------------------------------------------|---------------------------------------------------|
| [`vacancy.py`](src/job_matcher/vacancy.py)   | `Vacancy` model and its validation rules          |
| [`parser.py`](src/job_matcher/parser.py)     | `VacancyParser`: model call, validation and retry |
| [`prompts.py`](src/job_matcher/prompts.py)   | loads the prompts from `prompts/*.md`             |
| [`api.py`](src/job_matcher/api.py)           | endpoints, error responses and the time limit     |
| [`settings.py`](src/job_matcher/settings.py) | settings from environment variables               |

## Setup

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.15 if it is missing.

```bash
uv sync
cp .env.example .env
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

To use an API key, put it in `.env`, which is git-ignored. With `ant auth login`, leave `ANTHROPIC_API_KEY` blank there.

| Variable               | Default             | Meaning                                              |
|------------------------|---------------------|------------------------------------------------------|
| `ANTHROPIC_API_KEY`    | –                   | API key; not needed after `ant auth login`           |
| `ANTHROPIC_MODEL`      | `claude-sonnet-5-5` | Claude model                                         |
| `ANTHROPIC_MAX_TOKENS` | `4096`              | output limit of one model call, thinking included    |
| `ANTHROPIC_TIMEOUT`    | `60`                | timeout of one HTTP call to Anthropic, in seconds    |
| `REQUEST_TIMEOUT`      | `60`                | limit for the whole request, in seconds              |

An invalid value stops the service at startup. Missing credentials show up only on the first request, as a 500.

## Running

```bash
uv run --env-file .env uvicorn job_matcher.api:app --port 8000
```

`GET /health` reports that the service is up, and `/docs` has interactive API documentation.

`POST /api/vacancies/parse` takes `{"text": "..."}`, up to 50,000 characters. With `jq`, a text file can be sent as is:

```bash
jq -Rs '{text: .}' vacancy.txt | curl -s localhost:8000/api/vacancies/parse \
  -H 'Content-Type: application/json' --data @-
```

It takes 2–4 seconds and costs about $0.013 with the default model. The response for the Logicalis vacancy of the
eval dataset, whose text is in Spanish:

```json
{
  "title": "AI Engineer Junior",
  "company": "Logicalis Spain",
  "location": "Barcelona, Spain",
  "workFormat": "HYBRID",
  "grade": "JUNIOR",
  "salary": null,
  "requiredSkills": ["ChatGPT", "Microsoft Copilot", "Claude", "GitHub Copilot", "Python", "JavaScript", "REST APIs",
                     "relational databases"],
  "niceToHaveSkills": ["Generative AI", "LLMs", "prompting", "AI agents", "RAG", "React", "FastAPI", "Flask", "Django"],
  "languages": [],
  "relocation": null
}
```

A field the vacancy doesn't state is `null`; a list with nothing in it is `[]`. A stated salary looks like
`{"min": 70000, "max": 100000, "currency": "EUR", "period": "YEAR"}`.

### Errors

Errors are [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) responses (`application/problem+json`).

| Status | When                                                       | Extra field                                  |
|--------|------------------------------------------------------------|----------------------------------------------|
| 400    | blank or too long `text`, missing or malformed JSON        | `errors`, e.g. `["text: must not be blank"]` |
| 422    | the model's answer is still invalid after the one retry    | `errors`, e.g. `["title: Field required"]`   |
| 502    | Anthropic failed, refused or returned no text              | `providerStatus` for API errors, e.g. `429`  |
| 504    | the request took longer than `REQUEST_TIMEOUT`             | –                                            |

## Tests

```bash
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

The 241 tests need neither the network nor a key. The real SDK client runs in them; only its HTTP connection is
[replaced](tests/fake_anthropic.py).

## Eval

The dataset has 15 real AI engineering vacancies, each with a hand-checked label; its
[README](tests/resources/eval/README.md) has the labelling guide. The eval scores 13 fields per vacancy: an exact match
for enums, relocation and the salary parts, normalised text for title, company and location, and F1 for skills and
languages. It fails below 85% overall.

- **Offline**, part of `uv run pytest`: replays recorded model answers through the real parser. The recordings come from
  the Java version and give the same 89.0% as there, which shows that the parser and the scoring were ported correctly.
  Report: `reports/offline-eval-report.md`.
- **Live**: calls the model, takes about 35 seconds and costs about $0.20. Report: `reports/eval-report.md`.

  ```bash
  uv run --env-file .env pytest -m live
  ```

  With `EVAL_RECORD=1` in front, it also replaces the recordings of the offline eval.

Latest live result, `claude-sonnet-5-5`, 2026-12-30: **94.1% overall**, every vacancy valid on the first answer.

| Field                                  | Accuracy |
|----------------------------------------|---------:|
| work format, grade, salary, relocation |   100.0% |
| languages (F1)                         |    94.4% |
| title, company, location               |    93.3% |
| required skills (F1)                   |    76.4% |
| nice-to-have skills (F1)               |    72.8% |

Skills score lowest partly because names are compared as text: `LLMs` instead of `LLM` counts as wrong.

## Comparison with the Spring AI version

Both versions were measured on 2026-12-30 on the same machine (Apple M4 Max), with default settings.

|                                          | Java, Spring AI | Python, SDK |
|------------------------------------------|----------------:|------------:|
| Main code, lines                         |             547 |         296 |
| Main code, files                         |              25 |           7 |
| Unit tests, lines                        |             764 |         730 |
| Runtime libraries, direct / all          |          4 / 95 |      4 / 21 |
| Startup until the health check answers   |          1.88 s |      0.95 s |
| Memory after startup                     |          350 MB |      121 MB |
| Full test run from scratch               |           6.3 s |       1.9 s |

Java was measured on a copy cut down to the parser, because the original also has `/match` and experiments. Lines
leave out blanks, comments, docstrings and prompts. Startup and memory are medians of 10 runs. The Java test run
includes compilation, and the test suites are different.

### What was easier in Python

- **One model for the schema and validation.** SDK support for Pydantic gives the schema in one call. In Java, a
  [converter](https://github.com/Mangamaunu/job-matcher/blob/main/src/main/java/com/jobmatcher/llm/RawAnswerConverter.java)
  of about 70 lines keeps the raw answer and works around `$defs` being lost on the way to the API.
- **The time limit.** It is one `asyncio.timeout` block in [`api.py`](src/job_matcher/api.py), and it cancels the HTTP
  call. In Java it takes 95 lines: a
  [virtual thread, an interrupt and an advisor](https://github.com/Mangamaunu/job-matcher/blob/main/src/main/java/com/jobmatcher/llm/RequestDeadline.java),
  and a call already under way may still run on.
- **Cross-field checks.** `min <= max` is a method on the model. Bean Validation needs an annotation and a validator
  class.

### What was easier with Spring AI

- **Ready-made parts.** Problem responses, health checks and configuration come with Spring Boot. Here the
  [error responses](src/job_matcher/api.py) and [settings](src/job_matcher/settings.py) are written by hand.
- **Changing the provider.** `ChatClient` hides the provider, so most of the code would stay. This version is tied to
  Anthropic.

### Where there is more control

In Python. The request is built in one place, and the whole response is available, so the parser can check
`stop_reason` and use new API parameters as soon as the SDK has them. Spring AI is extended through advisors and
converters, and its defaults are easier to miss.

The schema shows why that matters. Both versions use the same prompts and model, but the schemas they send differ:

| Live eval                 | Runs | Overall accuracy |
|---------------------------|-----:|-----------------:|
| Java                      |    5 |       89.0–92.4% |
| Python                    |    2 |     93.7%, 94.1% |
| Python with Java's schema |    1 |            88.9% |

Three of the Java runs are the baseline of [its experiments](https://github.com/Mangamaunu/job-matcher#experiments).

With Java's schema, the Python parser made the same mistakes as Java, such as a grade or a currency that the vacancy
doesn't state. That points to the schema as the cause of the gap, not the language. Java's schema lists the fields
alphabetically and doesn't allow `null`; Python's keeps the order of the model, allows `null` and adds hints like
`{minLength: 1}`. These differences were tested only together, in one run, and 15 vacancies is a small dataset.

### Which one to choose

For a small service around one model, the SDK with Pydantic takes less code and hides less. Spring AI makes sense in an
existing Spring application, or when the provider may change.
