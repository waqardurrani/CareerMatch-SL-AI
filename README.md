# CareerMatch AI

*Your experience. Their requirements. A better application.*

CareerMatch AI compares a job advertisement with your existing CV and produces:

1. **CV keywords & skills recommendations** - matched skills, underrepresented skills, recommended keywords, potential gaps and wording improvements, each with priority, CV evidence, reason and suggested section.
2. **A customised cover letter** - editable, copyable, regenerable, exportable to Word.

Python + **Streamlit** UI, hosted on Render (free plan). AI requests are routed **in random order across OpenRouter, Groq and Google Gemini**, skipping any provider that has run out of free quota. No database, nothing stored.

---------------------------------------------------------------------------

## How multi-provider routing works

Each LLM request (an analysis uses two) goes through `providers/provider_pool.py`:

1. Estimate the tokens needed (prompt size + output cap).
2. Drop every provider/model that is **cooling down** (after a 429), has used up its **local request/token budget**, was told by response headers it has too few tokens left, or is known to be **too small** for this request.
3. Try the rest in **random order** (providers shuffled, then each provider's models shuffled).
4. On 429 / outage / invalid key / unavailable model / bad output, record a cooldown and **fail over** to the next one. At most 4 upstream attempts per request, never an endless loop.
5. If nothing is available, show: *"All configured free AI providers are at their limits right now. Please try again in about N minute(s)."*

Quota knowledge comes from three places: published free-tier numbers (defaults, editable by environment variable), live Groq `x-ratelimit-*` headers, and 429 `Retry-After`/`retryDelay` hints. All state is in memory and resets when the Render instance restarts or sleeps.

| Provider | Free-tier limits used for budgeting (published at time of writing; they change) | Cost | Key setting |
|---|---|---|---|
| OpenRouter `:free` models / `openrouter/free` router | 20 requests/min; 50 requests/day (1,000/day after ever buying >= $10 credits) | $0 for `:free` ids; any non-free id is blocked in code | `OPENROUTER_API_KEY`, `OPENROUTER_RPD` |
| Groq `llama-3.3-70b-versatile` | 30 RPM, 1,000 RPD, 12K tokens/min, 100K tokens/day | $0 on the Free plan | `GROQ_API_KEY`, `GROQ_MODELS` |
| Groq `llama-3.1-8b-instant` | 30 RPM, 14,400 RPD (token caps learned from headers) | $0 on the Free plan | same |
| Groq `openai/gpt-oss-120b` / `-20b` | 30 RPM, 1,000 RPD (token caps learned from headers) | $0 on the Free plan | same |
| Google Gemini | Google no longer publishes one number; limits are per project and shown in AI Studio. Community reports show ~5 RPM (Flash) / ~10 RPM (Flash-Lite). Default budget: 5 RPM, rest handled by 429s | $0 on the free tier | `GEMINI_API_KEY`, `GEMINI_MODELS`, `GEMINI_RPM` |
| Render web service | Free plan: sleeps after ~15 min idle (about a minute to wake), 512 MB RAM, 0.1 CPU, ephemeral disk (check Render's current docs) | $0 | - |

**Read this about "free":**
- OpenRouter is enforced in code: only `:free` models or the `openrouter/free` router can be called.
- Groq and Gemini decide free vs paid **by account, not by model name**, so the code can only use the models you list and cannot see billing. **Use keys from accounts with billing disabled/not enabled.** If you add a billing method to those accounts, usage beyond free limits may be charged.
- **Data privacy:** free tiers can use your submitted text to improve products (Google says so for free-tier Gemini). Because requests are routed randomly, any configured provider may receive a given CV. The app shows this in its privacy notice and requires acknowledgement. If that is unacceptable, configure only providers whose terms you accept (`LLM_PROVIDER=groq`, etc.).
- Gemini access changes: Google restricts the 2.5 models to projects with prior usage and points new projects to the 3.x models. Defaults list 3.x first with 2.5 last; a "model not found" response simply skips that model for an hour. Update `GEMINI_MODELS` to whatever your AI Studio project lists.

## Architecture

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `app.py`, `.streamlit/config.toml` | Streamlit UI, session state, downloads, copy buttons |
| Workflow | `core/pipeline.py` | Validation, rate limits, run/regenerate, user-safe errors (UI-independent, unit-tested) |
| Business logic | `core/analysis_engine.py` | Two-request pipeline, title resolution, evidence reconciliation, scoring |
| Text analysis | `core/job_parser.py`, `cv_parser.py`, `text_cleaner.py`, `skill_extractor.py`, `skill_matcher.py` | Exact -> synonym -> RapidFuzz hint matching |
| Output safety | `core/output_validator.py` | Pydantic schemas, JSON extraction, factual guardrails |
| AI providers | `providers/base_provider.py`, `openrouter_provider.py`, `groq_provider.py`, `gemini_provider.py`, `provider_pool.py`, `mock_provider.py`, `model_registry.py` | Common interface; quota-aware random routing |
| Generation | `generators/*`, `prompts/*.txt` | Editable prompts, letter assembly, report rendering |
| Documents | `exporters/docx_generator.py` | A4, Calibri 11, three Word documents (generated in memory) |
| Security | `security/input_validation.py`, `rate_limiter.py`, `privacy.py` | Sanitising, SSRF-safe fetch, throttling, privacy notice |

**Cost control:** two LLM requests per analysis (1 = extract + contextual match, 2 = write both outputs); a malformed reply triggers at most one extra correction request; regenerating the letter costs one request and reuses the session's analysis.

**Matching:** exact whole-word match, synonym/related-term match from `data/skill_synonyms.json`, RapidFuzz similarity as a *hint only*, then LLM contextual judgement (`direct` / `indirect` / `none`). Evidence the model quotes is verified against your CV; unverifiable evidence is stripped and the item becomes a gap. The 0-100 relevance indicator = 40% exact + 25% synonym + 35% contextual (configurable) and is not a probability of being shortlisted.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY` | empty | Set any or all. No keys => offline **mock mode** |
| `LLM_PROVIDER` | `auto` | `auto` (all providers with keys), a list such as `groq,gemini`, or `mock` |
| `OPENROUTER_AUTO_FREE_MODEL` | `openrouter/free` | Must be `:free` or an allowed free router |
| `OPENROUTER_RPM` / `OPENROUTER_RPD` | `20` / `50` | Local OpenRouter budget (set RPD 1000 if you bought >= $10 credits) |
| `GROQ_MODELS` | 70b, gpt-oss-120b, 8b-instant | Only these Groq models are ever used |
| `GEMINI_MODELS` | 3.5-flash-lite, 3.8-flash, 2.5-flash-lite | Only these Gemini models are ever used |
| `GEMINI_RPM` / `GEMINI_RPD` | `5` / `0` | Local Gemini budget (0 = rely on 429s) |
| `PROVIDER_COOLDOWN_SECONDS` | `60` | Skip a provider this long after an un-hinted 429 |
| `ENABLE_MOCK_IN_UI` | `false` | Offer the mock provider in the selector even with real keys |
| `MAX_JOB_CHARS` / `MAX_CV_CHARS` | `12000` / `15000` | Input limits |
| `MAX_OUTPUT_TOKENS` / `LLM_TIMEOUT_SECONDS` | `2500` / `90` | Output cap / request timeout |
| `MAX_CONCURRENT_ANALYSES` | `2` | Global concurrency limit |
| `RATE_LIMIT_PER_CLIENT` / `RATE_LIMIT_WINDOW_SECONDS` / `GLOBAL_RATE_LIMIT_PER_HOUR` | `3` / `600` / `40` | Per-visitor and global throttles |
| `WEIGHT_EXACT` / `WEIGHT_SYNONYM` / `WEIGHT_CONTEXT` | `0.40` / `0.25` / `0.35` | Relevance score weights |
| `APP_ACCESS_CODE` | empty | Optional gate for early testing (not real authentication) |
| `LOG_LEVEL` | `INFO` | Logs never contain CV or job text |

## Run locally

```bash
git clone <your-repo-url> careermatch-ai && cd careermatch-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export GROQ_API_KEY=...        # optional; any of the three keys. No keys => mock mode
streamlit run app.py           # http://localhost:8501
python -m pytest               # 150+ tests, no network or keys needed
```

Free keys: https://openrouter.ai/keys, https://console.groq.com/keys, https://aistudio.google.com/apikey

## Deploy to Render (free plan)

1. **Create a GitHub repository** (`New repository`, name `careermatch-ai`, no README).
2. **Upload the source:** `git init && git add . && git commit -m "Initial commit" && git branch -M main && git remote add origin <url> && git push -u origin main` (or upload through the GitHub web UI keeping the folder structure; never upload `.env`).
3. **Create the service:** Render dashboard -> *New +* -> *Web Service* (or *Blueprint* to use `render.yaml` and skip steps 4-7).
4. **Connect the repository** (authorise Render's GitHub app, select `careermatch-ai`).
5. **Build command:** `pip install --upgrade pip && pip install -r requirements.txt`
6. **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false`. Instance type **Free**, runtime Python 3.
7. **Environment variables:** `PYTHON_VERSION=3.12.3`, and at least one of `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`; optionally `APP_ACCESS_CODE`. Under *Advanced* set **Health Check Path** to `/_stcore/health`.
8. **Deploy** (*Create Web Service*). Later pushes to `main` redeploy automatically.
9. **Verify:** open `https://<service>.onrender.com/_stcore/health` (returns `ok`), then the root URL. The *Provider status* section at the bottom lists the active providers; an info banner saying "Mock mode" means no key was detected.
10. **Troubleshoot:**
    - *Build fails*: check `PYTHON_VERSION` and the failing package in the build log.
    - *"No open ports detected"*: the start command must bind `--server.port $PORT --server.address 0.0.0.0`.
    - *Page loads but never finishes connecting*: do not put another proxy/CDN in front that blocks WebSockets.
    - *Mock mode banner*: keys missing or misspelled; save env vars and redeploy.
    - *"All configured free AI providers are at their limits"*: every provider is cooling down or out of quota; wait the stated minutes, add another provider key, or lower traffic.
    - *Gemini always skipped*: your project may not have access to the listed models; set `GEMINI_MODELS` to ones shown in AI Studio.
    - *Out-of-memory restarts*: set `MAX_CONCURRENT_ANALYSES=1` (measured baseline is about 60-100 MB).

## Privacy & security summary

- No database; nothing persisted. Results live in the browser session; Word files are built in memory and never touch disk.
- Privacy notice + explicit acknowledgement before processing; it names all three providers and the free-tier training caveat.
- Logs record error class names only, never CV/job text. Streamlit usage stats are off.
- SSRF protection: HTTPS only (HTTP upgraded), port 443, no credentials, all DNS answers must be public IPs, every redirect re-validated, 10 s timeout, 1 MB cap. LinkedIn URLs are never fetched.
- Per-client and global rate limits, concurrency cap, optional `APP_ACCESS_CODE`, input length limits.
- Prompt-injection hardening: user text is passed as JSON data with delimiter defanging; model output is schema-validated and fact-checked against the CV.
- Clipboard buttons embed text as an escaped JS string (`<`, `>`, `&` unicode-escaped) so user or model text cannot break out of the script.

## Customising

- **Skills dictionary:** `data/skill_synonyms.json` (`category -> canonical skill -> [synonyms]`), no code change needed.
- **Prompts:** `prompts/*.txt`.
- **New provider:** subclass `providers/base_provider.LLMProvider`, register it in `core/pipeline.build_provider`, and add limits in `provider_pool.py`.

## Known limitations

- **Not verified:** Render deployment; live calls to OpenRouter, Groq and Gemini with real keys (adapters are tested against stubbed HTTP shaped like each API); behaviour in a real browser (UI logic is tested with Streamlit's `AppTest`, and the server was started and health-checked, but clipboard buttons and layout were not viewed in a browser).
- Quota tracking is per instance and in memory: it resets on restart/sleep, and several instances would not share it.
- Free-tier quality varies by model, and a provider may return invalid JSON; one automatic correction is attempted, and the next attempt may use a different provider.
- Per-client limiting uses the connection IP reported by Streamlit; behind a proxy this can group users, so the global hourly limit is the real protection for your keys.
- After editing the cover letter, click outside the box (or Ctrl+Enter) before copying/downloading so Streamlit registers the edit.
- If the job title is missing from the advertisement, the first request is already spent when you are asked for it (the quota credit is returned, the provider call is not).
- English CVs/ads are the tested scope. PDF/DOCX upload is out of scope. Calibri is used because Aptos is not on every machine.
