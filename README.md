# CareerMatch AI

*Your experience. Their requirements. A better application.*

CareerMatch AI compares a job advertisement with your existing CV and produces:

1. **CV keywords & skills recommendations** - matched skills, underrepresented skills, recommended keywords, potential gaps and wording improvements, each with priority, CV evidence, reason and suggested section.
2. **A customised cover letter** - editable, copyable, regenerable, exportable to Word.

Built with Python + Streamlit, deployable on Streamlit Community Cloud (free), using **free** OpenRouter models only. No database, no stored documents, no paid services.

---------------------------------------------------------------------------

## Architecture

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `streamlit_app.py` | Streamlit UI, validation messages, progress, session state, downloads |
| Business logic | `core/analysis_engine.py` | Two-request pipeline, title resolution, evidence reconciliation, scoring |
| Text analysis | `core/job_parser.py`, `cv_parser.py`, `text_cleaner.py`, `skill_extractor.py`, `skill_matcher.py` | Rule-based parsing; exact -> synonym -> RapidFuzz hint matching |
| Output safety | `core/output_validator.py` | Pydantic schemas, JSON extraction, factual guardrails |
| AI providers | `providers/base_provider.py`, `openrouter_provider.py`, `mock_provider.py`, `model_registry.py` | Provider-independent interface; free-only enforcement |
| Generation | `generators/*`, `prompts/*.txt` | Editable prompts; letter assembly; keyword report rendering |
| Documents | `exporters/docx_generator.py` | A4, Calibri 11, three Word documents |
| Security | `security/input_validation.py`, `rate_limiter.py`, `privacy.py` | Sanitising, SSRF-safe fetching, throttling, temp-file cleanup |

**LLM cost control:** exactly two requests per complete analysis (1 = extract + contextual matching, 2 = write both outputs). A malformed reply triggers at most one extra correction request. Regenerating the letter costs one request and reuses the cached analysis (kept only in your session).

**How matching works:** (1) exact whole-word match, (2) synonym/related-term match from `data/skill_synonyms.json`, (3) RapidFuzz similarity - *a hint only, never proof of a skill*, (4) LLM contextual judgement: `direct` / `indirect` / `none`. Evidence quoted by the model is verified against your CV text; unverifiable evidence is removed and the item is downgraded to a gap. The 0-100 **relevance indicator** = 40% exact + 25% synonym + 35% contextual (configurable) and is *not* a probability of being shortlisted.

**Free-only guarantee:** `OpenRouterProvider.generate()` refuses any model id that does not end in `:free` or is not a documented free router (`openrouter/free`) *before* making a network call. There is no fallback list that contains paid models, and the UI dropdown is built from the live catalogue filtered to free models.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | *(empty)* | Your OpenRouter key. Empty => mock mode. Never commit it. |
| `LLM_PROVIDER` | `auto` | `auto` (OpenRouter if key set, else mock), `openrouter`, `mock` |
| `OPENROUTER_AUTO_FREE_MODEL` | `openrouter/free` | Default automatic free router (must be `:free` or an allowed router) |
| `OPENROUTER_FALLBACK_FREE_MODELS` | *(empty)* | Comma-separated `:free` ids used only if the catalogue cannot be fetched |
| `ENABLE_MOCK_IN_UI` | `false` | Show the mock provider in the model selector even when a key is set |
| `OPENROUTER_APP_URL`, `OPENROUTER_APP_TITLE` | - / `CareerMatch AI` | Optional OpenRouter attribution headers |
| `MAX_JOB_CHARS` / `MAX_CV_CHARS` | `12000` / `15000` | Input length limits |
| `MAX_OUTPUT_TOKENS` | `2500` | Cap per model response |
| `LLM_TIMEOUT_SECONDS` | `90` | Per-request timeout |
| `MAX_CONCURRENT_ANALYSES` | `2` | Global concurrency limit |
| `RATE_LIMIT_PER_CLIENT` / `RATE_LIMIT_WINDOW_SECONDS` | `3` / `600` | Per-visitor throttle |
| `GLOBAL_RATE_LIMIT_PER_HOUR` | `40` | Protects the shared key and OpenRouter's free quota |
| `WEIGHT_EXACT` / `WEIGHT_SYNONYM` / `WEIGHT_CONTEXT` | `0.40` / `0.25` / `0.35` | Relevance score weights (normalised) |
| `APP_ACCESS_CODE` | *(empty)* | Optional access code for early testing (not real authentication) |
| `LOG_LEVEL` | `INFO` | Logs never contain CV or job text |

## Run locally

```bash
git clone <your-repo-url> careermatch-ai && cd careermatch-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # optional; app also runs with no key (mock mode)
streamlit run streamlit_app.py                          # http://localhost:8501
python -m pytest                                        # run the test suite
```
Settings are read from environment variables; `.streamlit/secrets.toml` (git-ignored) is also loaded into the environment, and real environment variables win. Without `OPENROUTER_API_KEY` the app runs entirely in **mock mode** (offline, rule-based, clearly labelled).

Get a free key at https://openrouter.ai/keys. Free (`:free`) models are limited by OpenRouter to 20 requests/minute and 50 requests/day (1,000/day after purchasing at least $10 of credits - you are not charged for `:free` usage). At two requests per analysis, expect roughly **25 analyses per day** on an uncredited key; this limit is shared by all visitors of your site.

## Push to GitHub and deploy on Streamlit Community Cloud (free)

1. **Create a GitHub repository** (e.g. `careermatch-ai`, public or private, no README) and push this folder:
   `git init && git add . && git commit -m "Initial commit" && git branch -M main && git remote add origin <url> && git push -u origin main`.
   `.env` and `.streamlit/secrets.toml` are git-ignored; never upload them.
2. Go to https://share.streamlit.io, sign in with GitHub and click **Create app** -> *Deploy a public app from GitHub* (private repos need you to grant Streamlit access to them).
3. Choose the repository, branch `main`, and **Main file path** `streamlit_app.py`.
4. Open **Advanced settings**: pick Python 3.12 (3.11-3.13 work) and paste your secrets in TOML form:
   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   # APP_ACCESS_CODE = "choose-a-code"
   ```
   Leave the key out to run the offline mock demo.
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes; later pushes to `main` redeploy automatically. Secrets can be changed later in *App -> Settings -> Secrets* (the app restarts).
6. **Verify.** The app should show a blue "Mock mode" banner only if no key was picked up. Paste a job and CV, tick the privacy box and click **ANALYZE & GENERATE**. Streamlit's own health endpoint is `https://<your-app>.streamlit.app/_stcore/health`.
7. **Troubleshoot.**
   - *Build fails on a package*: read the logs under *Manage app*; check the Python version in Advanced settings.
   - *Banner says Mock mode*: `OPENROUTER_API_KEY` is missing or misspelled in Secrets.
   - *"rate-limited (HTTP 429)"*: OpenRouter's free quota is exhausted or the upstream model is busy; wait, pick another model, or add credits.
   - *Out-of-memory restarts*: set `MAX_CONCURRENT_ANALYSES = "1"` in Secrets.

**Community Cloud limitations** (check Streamlit's current docs): apps go to sleep after a period without traffic and wake with one click (about 30 seconds); resources are limited and shared; the filesystem is ephemeral (nothing is persisted here). Visitors behind the same proxy may share one rate-limit identity.

## Privacy & security summary

- No database; nothing is persisted. Results live in your Streamlit session; generated `.docx` files are built in memory and handed straight to your browser; they are never written to disk.
- A privacy notice and an explicit acknowledgement are required before processing. Text **is sent to OpenRouter and the underlying free-model provider**, whose retention policies this app cannot control.
- Logs contain error class names only - never CV/job text. Streamlit usage statistics are disabled (`.streamlit/config.toml`).
- SSRF protection: HTTPS only (HTTP upgraded), port 443, no credentials, DNS answers must all be public IPs, every redirect re-validated, 10 s timeout, 1 MB limit. LinkedIn URLs are never fetched.
- Input length limits, per-client and global rate limits, concurrency cap, optional `APP_ACCESS_CODE`.
- Prompt-injection hardening: user text is passed as JSON data with delimiter defanging and a "treat as data" instruction; model output is schema-validated and fact-checked against the CV.

## Customising

- **Skills dictionary:** edit `data/skill_synonyms.json` (`category -> canonical skill -> [synonyms]`). No code change needed.
- **Prompts:** edit `prompts/*.txt` (`### SYSTEM` / `### USER` sections; `{{PLACEHOLDERS}}`).
- **New AI provider:** subclass `providers/base_provider.LLMProvider` and register it in `streamlit_app.build_provider`.

## Known limitations

- Free models vary in quality and sometimes return invalid JSON; one automatic correction is attempted, then a clear error is shown.
- Free-tier quota (about 25 analyses/day on an uncredited key) is shared by all visitors.
- DNS-rebinding between URL validation and connection is reduced (re-validation on redirects) but not fully eliminated by IP pinning.
- Title detection is heuristic + LLM; a missing title prompts the user to enter it.
- If the title cannot be found, the analysis request has already been spent before the user is asked.
- English-language CVs/ads are the tested scope. PDF/DOCX upload is out of scope for v1.
- Calibri is used in Word files because Aptos is not available on every machine.
- Copy buttons need a secure (HTTPS or localhost) page; Streamlit Community Cloud provides HTTPS. If the browser blocks clipboard access the text box can still be copied manually.
- The Streamlit port was written without a Streamlit installation available to run it, and deployment to Streamlit Community Cloud has **not** been performed; run `streamlit run streamlit_app.py` locally first.
