# Vera Bot - Quantum Coder

## magicpin AI Challenge Submission

**Team**: Quantum Coder  
**Member**: Prashanna Kumar Yadav  
**Contact**: yadavprashanna@gmail.com  

## Architecture

Single-file FastAPI bot implementing the 4-context LLM composition framework. Uses Groq's `llama-3.3-70b-versatile` with `AsyncGroq` for non-blocking trigger and reply composition. `GROQ_API_KEYS` can hold comma-separated fallback keys; quota/auth failures disable only the failing key temporarily before Vera tries the next key/model and then the deterministic composer.

## Approach

- Trigger-kind routing: 20+ trigger kinds each get a specific composition formula
- Category voice injection: dentists get peer-clinical, salons get warm-practical, restaurants get operator language, gyms get no-shame coaching, pharmacies get precise trust language
- Context assembly: all 4 layers (category + merchant + trigger + customer) fed to the LLM
- Anti-hallucination: prompts require only received context; deterministic fallback also uses only pushed JSON
- Auto-reply detection: canned WhatsApp patterns, 3-tier response (nudge -> wait -> end)
- Intent detection: hard_no > commit > auto_reply > question > normal
- Suppression: keys prevent duplicate sends per trigger
- Temperature: 0.0 for deterministic output
- `VERA_FORCE_DETERMINISTIC=1` is available for local exhaustive endpoint audits; leave it unset in production.

## Local Testing

```bash
pip install -r requirements.txt
cp .env.example .env
# Fill GROQ_API_KEY, or GROQ_API_KEYS for comma-separated fallback keys.
uvicorn main:app --reload --port 8080
```

In `judge_simulator.py`, set `BOT_URL="http://localhost:8080"`, `LLM_PROVIDER="groq"`, `LLM_API_KEY=<your key>`, and `LLM_MODEL="llama-3.3-70b-versatile"`, then run:

```bash
python judge_simulator.py
```

## Deployment

The included `render.yaml` defines one Render free-tier web service. Set `GROQ_API_KEY` or `GROQ_API_KEYS` in the Render dashboard, deploy from a GitHub/GitLab/Bitbucket repository, then verify `/v1/healthz`.

For Render free tier, keep the service warm with a cron-job.org ping to `/v1/healthz` every 10 minutes.
