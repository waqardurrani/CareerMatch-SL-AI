"""Privacy notice text. Generated documents are produced in memory only, so no temp files exist to clean up."""
from __future__ import annotations


PRIVACY_NOTICE = """\
**Privacy notice - please read before submitting**

- CareerMatch AI has no database and does not permanently store your CV, job description or generated documents.
  Results are kept only in your current browser session and are discarded when you close or refresh the page.
  Word files are created in memory and are never written to the server's disk.
- To generate results, the text you submit is **sent to an external AI provider**: OpenRouter (and the free model
  provider it routes to), Groq, or Google Gemini. Each request is sent to one of them, chosen at random among those
  with free capacity left, so any of them may receive your text.
- Those providers have their own logging and retention policies, which vary and may change. **Free tiers in
  particular may use submitted content to improve their products** (for example, Google states that free-tier Gemini
  prompts and responses are used to improve its products). This application cannot guarantee confidentiality or
  zero retention by any provider.
- Do not submit information you are not comfortable sharing, such as national ID numbers, bank details or health data.
- The app does not log the content of your CV or job description.
"""

ACK_LABEL = "I have read the privacy notice and consent to my text being sent to an external AI provider."
