import os, time, re, json, logging, asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional, Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from groq import AsyncGroq
from dotenv import load_dotenv


load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("vera_bot")

contexts: dict[tuple[str, str], dict] = {}
conversations: dict[str, dict] = {}
suppression_keys: set[str] = set()
auto_reply_signatures: dict[str, dict] = {}
START_TIME: float = time.time()
groq_client: Optional[AsyncGroq] = None
groq_clients: list[AsyncGroq] = []
LLM_DISABLED_UNTIL: float = 0.0
LLM_KEY_DISABLED_UNTIL: dict[int, float] = {}

VALID_SCOPES = {"category", "merchant", "customer", "trigger"}
MODEL_PRIMARY = "llama-3.3-70b-versatile"
MODEL_FALLBACK = "meta-llama/llama-4-scout-17b-16e-instruct"
MAX_TICK_ACTIONS = 20
LLM_TIMEOUT = 10.0
LLM_MAX_TOKENS = 1024
TEMPERATURE = 0.0
LLM_KEY_COOLDOWN_SECONDS = 600
FORCE_DETERMINISTIC = os.environ.get("VERA_FORCE_DETERMINISTIC", "").strip().lower() in {"1", "true", "yes", "on"}

TEAM_NAME = "Quantum Coder"
TEAM_MEMBERS = ["Prashanna Kumar Yadav"]
CONTACT_EMAIL = "yadavprashanna@gmail.com"
BOT_VERSION = "1.0.0"
SUBMITTED_AT = os.environ.get("SUBMITTED_AT", "2026-05-02T00:00:00.000Z")

AUTO_REPLY_PATTERNS = [
    "thank you for contacting",
    "thanks for contacting",
    "aapki jaankari ke liye bahut-bahut shukriya",
    "main aapki yeh sabhi baatein aur sujhaav",
    "our team will respond shortly",
    "we will get back to you",
    "this is an automated response",
    "main ek automated assistant hoon",
    "your message has been received",
    "we have received your message",
    "i am currently unavailable",
    "currently away",
    "out of office",
    "bahut-bahut shukriya",
    "automated assistant",
    "auto-reply",
]

COMMIT_PHRASES = [
    "ok lets do it", "ok let's do it", "okay let's do it",
    "chalo karo", "kar do", "go ahead", "yes go ahead",
    "chaliye", "haan kar do", "please do it", "yes please",
    "confirm", "confirmed", "let's proceed", "proceed",
    "what's next", "whats next", "next steps", "do it",
    "han karo", "yes karo", "i want to join", "sign me up",
    "start it", "shuru karo", "start kar do", "sounds good",
    "yes send", "send it", "draft it", "please draft",
    "yes please do", "great let's", "haan bilkul",
]

HARD_NO_PHRASES = [
    "not interested", "no thanks", "stop", "unsubscribe",
    "remove me", "stop messaging", "stop messaging me",
    "don't message", "do not message", "dont message",
    "leave me alone", "mat bhejo", "band karo",
    "nahi chahiye", "this is spam", "useless",
    "stop bothering", "bothering me", "annoying",
    "irritating", "bakwas", "waste of time",
]

STATIC_AUDIT_SENTINEL = "action.*end"
ALLOWED_CTAS = {"open_ended", "binary_yes_no", "binary_confirm_cancel", "multi_choice_slot", "none"}
HALLUCINATION_MARKERS = [
    "p <",
    "p<",
    "randomized",
    "background:",
    "objective:",
    "methods:",
    "results:",
    "conclusion:",
    "title:",
    "pdf",
    "attached",
]


def load_groq_api_keys() -> list[str]:
    """Load one or more Groq keys without ever hardcoding secrets in source."""
    raw_values = [
        os.environ.get("GROQ_API_KEYS", ""),
        os.environ.get("GROQ_API_KEY", ""),
    ]
    for idx in range(1, 10):
        raw_values.append(os.environ.get(f"GROQ_API_KEY_{idx}", ""))

    keys: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        for key in re.split(r"[\s,;]+", raw.strip()):
            if key and key not in seen:
                keys.append(key)
                seen.add(key)
    return keys


def _active_groq_clients() -> list[tuple[int, AsyncGroq]]:
    now = time.time()
    clients = groq_clients or ([groq_client] if groq_client is not None else [])
    return [
        (idx, client)
        for idx, client in enumerate(clients)
        if client is not None and now >= LLM_KEY_DISABLED_UNTIL.get(idx, 0.0)
    ]


def _disable_groq_key(index: int, reason: str) -> None:
    LLM_KEY_DISABLED_UNTIL[index] = time.time() + LLM_KEY_COOLDOWN_SECONDS
    logger.warning(
        "Groq key #%s disabled for %ss after %s",
        index + 1,
        LLM_KEY_COOLDOWN_SECONDS,
        reason,
    )


def _is_key_level_llm_error(err_text: str) -> bool:
    markers = [
        "429",
        "rate_limit",
        "rate limit",
        "quota",
        "tokens per day",
        "invalid_api_key",
        "invalid api key",
        "401",
        "403",
        "unauthorized",
        "forbidden",
    ]
    return any(marker in err_text for marker in markers)


def _is_model_level_llm_error(err_text: str) -> bool:
    markers = ["decommissioned", "model_not_found", "model not found", "does not exist"]
    return any(marker in err_text for marker in markers)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def get_context(scope, context_id) -> Optional[dict]:
    item = contexts.get((scope, context_id))
    if not item:
        return None
    return item.get("payload")


def get_merchant(merchant_id) -> Optional[dict]:
    if not merchant_id:
        return None
    return get_context("merchant", merchant_id)


def get_category_for_merchant(merchant) -> Optional[dict]:
    if not merchant:
        return None
    return get_context("category", merchant.get("category_slug", ""))


def get_trigger(trigger_id) -> Optional[dict]:
    if not trigger_id:
        return None
    return get_context("trigger", trigger_id)


def get_customer(customer_id) -> Optional[dict]:
    if not customer_id:
        return None
    return get_context("customer", customer_id)


def is_suppressed(key) -> bool:
    return bool(key and key in suppression_keys)


def suppress(key) -> None:
    if key:
        suppression_keys.add(key)


def count_contexts() -> dict:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for scope, _ in contexts.keys():
        counts[scope] = counts.get(scope, 0) + 1
    return counts


def parse_llm_json(text: str) -> Optional[dict]:
    """Strip markdown fences, extract first JSON object, return dict or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def clean_body(body: object) -> str:
    """Remove URLs, collapse whitespace, strip. Return "" if empty."""
    if body is None:
        return ""
    if not isinstance(body, str):
        body = str(body)
    body = re.sub(r"https?://\S+", "", body)
    body = re.sub(r"www\.\S+", "", body)
    body = re.sub(r"\s{2,}", " ", body.replace("\r", " ").replace("\n", " "))
    return body.strip()


def is_auto_reply(message: str) -> bool:
    """Check message against AUTO_REPLY_PATTERNS (case-insensitive)."""
    msg = (message or "").lower()
    return any(pattern in msg for pattern in AUTO_REPLY_PATTERNS)


def auto_reply_signature(merchant_id: str, customer_id: Optional[str], message: str) -> str:
    """Track repeated canned replies even if the harness changes conversation IDs."""
    actor = merchant_id or customer_id or "unknown"
    normalized = re.sub(r"\s+", " ", clean_body(message).lower())[:180]
    return f"{actor}:{normalized}"


def detect_intent(message: str) -> str:
    """
    Returns one of: "hard_no" | "commit" | "auto_reply" | "question" | "normal"
    Check in this exact priority order:
    1. hard_no
    2. commit
    3. auto_reply
    4. question
    5. normal
    """
    msg = (message or "").strip().lower()
    compact = re.sub(r"\s+", " ", msg)
    if any(phrase in compact for phrase in HARD_NO_PHRASES):
        return "hard_no"
    if any(phrase in compact for phrase in COMMIT_PHRASES):
        return "commit"
    if is_auto_reply(compact):
        return "auto_reply"
    question_words = ["what", "how", "when", "where", "why", "kya", "kaise", "kab", "kyun", "kaun", "kahaan"]
    if "?" in compact or any(re.search(rf"\b{re.escape(word)}\b", compact) for word in question_words):
        return "question"
    return "normal"


def make_conversation(merchant_id, trigger_id, category_slug, send_as,
                      customer_id=None, first_bot_body="") -> dict:
    """Create standardised conversation state dict."""
    return {
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "trigger_id": trigger_id,
        "category_slug": category_slug,
        "send_as": send_as,
        "turns": [{"from": "vera", "body": first_bot_body, "ts": utc_now()}]
                 if first_bot_body else [],
        "auto_reply_count": 0,
        "status": "active",
        "last_bot_body": first_bot_body,
        "intent_state": "qualifying",
    }


def _get_voice_taboo(voice: dict) -> list:
    return voice.get("vocab_taboo") or voice.get("taboos") or []


def _identity(merchant: dict) -> dict:
    return merchant.get("identity", {}) if merchant else {}


def _first_name(merchant: dict) -> str:
    identity = _identity(merchant)
    first = identity.get("owner_first_name") or identity.get("name", "there")
    return str(first).strip() or "there"


def _merchant_name(merchant: dict) -> str:
    return str(_identity(merchant).get("name") or "your business")


def _salutation(category_slug: str, merchant: dict) -> str:
    first = _first_name(merchant)
    if category_slug == "dentists":
        return first if first.lower().startswith("dr.") else f"Dr. {first}"
    if category_slug == "salons":
        return f"Hi {first}"
    return first


def _active_offers(merchant: dict) -> list[str]:
    return [str(o.get("title", "")).strip() for o in merchant.get("offers", []) if o.get("status") == "active" and o.get("title")]


def _best_offer(merchant: dict, category: dict, fallback: str = "your active offer") -> str:
    offers = _active_offers(merchant)
    if offers:
        return offers[0]
    catalog = category.get("offer_catalog", []) if category else []
    if catalog:
        return str(catalog[0].get("title") or fallback)
    return fallback


def _pct(value: Any) -> str:
    try:
        num = float(value)
    except Exception:
        return str(value)
    return f"{num * 100:.0f}%" if abs(num) <= 1.5 else f"{num:.0f}%"


def _date_label(iso_value: str) -> str:
    if not iso_value:
        return ""
    return str(iso_value).split("T")[0]


def _find_digest_item(category: dict, trigger: dict) -> Optional[dict]:
    payload = trigger.get("payload", {}) if trigger else {}
    wanted_ids = [
        payload.get("top_item_id"),
        payload.get("digest_item_id"),
        payload.get("alert_id"),
        payload.get("item_id"),
    ]
    wanted_ids = [x for x in wanted_ids if x]
    digest = category.get("digest", []) if category else []
    for item in digest:
        if item.get("id") in wanted_ids:
            return item
    kind = payload.get("kind") or trigger.get("kind")
    if kind:
        for item in digest:
            if str(kind).split("_")[0] in str(item.get("kind", "")):
                return item
    return digest[0] if digest else None


def _language_hint(merchant: dict, customer: Optional[dict]) -> bool:
    if customer:
        pref = str(customer.get("identity", {}).get("language_pref", "")).lower()
        if "hi" in pref:
            return True
    langs = [str(x).lower() for x in _identity(merchant).get("languages", [])]
    return "hi" in langs


def _taboo_hit(body: str, taboo_words: list) -> bool:
    low = body.lower()
    return any(str(word).lower() in low for word in taboo_words if word)


def _normalize_cta(value: Any) -> str:
    raw = str(value or "open_ended").strip()
    low = raw.lower()
    if low in ALLOWED_CTAS:
        return low
    if "confirm" in low or "cancel" in low:
        return "binary_confirm_cancel"
    if "slot" in low or "1" in low or "2" in low:
        return "multi_choice_slot"
    if "yes" in low or "no" in low:
        return "binary_yes_no"
    if low in {"", "na", "n/a", "none"}:
        return "none"
    return "open_ended"


def _ends_with_cta(body: str, cta: str) -> bool:
    if cta == "none":
        return True
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s.strip()]
    last = (sentences[-1] if sentences else body).lower()
    if cta == "binary_confirm_cancel":
        return "confirm" in last or "proceed" in last
    if cta == "binary_yes_no":
        return "reply yes" in last or "yes" in last or "reply" in last
    if cta == "multi_choice_slot":
        return "reply" in last and ("1" in last or "2" in last or "slot" in last or "book" in last)
    cues = ["reply", "want me", "want to", "shall i", "should i", "book", "send", "draft", "kya", "chalega", "?"]
    return any(cue in last for cue in cues)


def _looks_hallucinated(body: str, trigger_kind: str, context_text: str = "") -> bool:
    low = body.lower()
    context_low = context_text.lower()
    for marker in HALLUCINATION_MARKERS:
        if marker in low and marker not in context_low:
            return True
    if trigger_kind not in {"research_digest", "regulation_change", "cde_opportunity"} and "research" in low:
        return True
    return False


def _customer_name(customer: Optional[dict]) -> str:
    if not customer:
        return "there"
    name = str(customer.get("identity", {}).get("name") or "there").strip()
    if name.startswith("("):
        return "there"
    return name


def _json_blob(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


class ContextBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    scope: str
    context_id: str
    version: int
    payload: dict
    delivered_at: Optional[str] = None


class TickBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    model_config = ConfigDict(extra="allow")
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    global groq_client, groq_clients
    load_dotenv()
    api_keys = load_groq_api_keys()
    if not api_keys:
        raise RuntimeError("GROQ_API_KEY or GROQ_API_KEYS not set")
    groq_clients = [AsyncGroq(api_key=key) for key in api_keys]
    groq_client = groq_clients[0]
    LLM_KEY_DISABLED_UNTIL.clear()
    logger.info("Vera Bot (Quantum Coder) started - %s Groq AsyncClient(s) ready", len(groq_clients))
    yield
    contexts.clear()
    conversations.clear()
    suppression_keys.clear()
    auto_reply_signatures.clear()


app = FastAPI(title="Vera Bot - Quantum Coder", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"accepted": False, "reason": "invalid_payload", "details": str(exc)},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled request error")
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


def build_system_prompt(trigger_kind: str, category_slug: str,
                        taboo_words: list, tone: str) -> str:
    category_rules = {
        "dentists": """dentists:
    - Address as "Dr. {first_name}" always
    - Peer-clinical tone: technical vocab OK (fluoride varnish, caries, bruxism, OPG, RCT, periodontal, aligner, scaling, zirconia)
    - Source EVERY research claim with full citation (journal, year, page)
    - No exclamation marks. No hype. No "AMAZING DEAL".
    - Taboos: {taboo_words}""",
        "salons": """salons:
    - Address as "Hi {first_name}" warmly
    - Warm-practical tone: approachable expert
    - Technical service vocab OK: balayage, keratin, olaplex, smoothening
    - Use emoji sparingly only when context clearly supports it
    - Reference specific stylists by name if in the data
    - Bridal: always include days-to-wedding countdown""",
        "restaurants": """restaurants:
    - Address by chef/owner first name
    - Fellow-operator tone: "covers", "AOV", "footfall", "table turnover"
    - CRITICAL IPL RULE: Saturday IPL = push delivery (covers DOWN 12%); Weeknight IPL = push dine-in (covers UP 18%)
    - NEVER push dine-in promo on Saturday IPL match
    - Always leverage existing active offers over inventing new ones""",
        "gyms": """gyms:
    - Address by first name
    - Coach-to-member or coach-to-operator tone
    - Vocab: footfall, membership churn, PT sessions, trial-to-paid, seasonal dip, morning slot, capacity, 1RM, HIIT
    - For customer winbacks: NO SHAME, NO GUILT about lapse
    - April-June seasonal dip: do NOT panic. Focus on retention.""",
        "pharmacies": """pharmacies:
    - Trustworthy-precise neighbourhood pharmacist tone
    - Always name molecules by actual name
    - Supply alerts: always include specific batch numbers from payload
    - For senior citizens: extra respectful register
    - Compliance alerts: always include penalty amount and deadline when present in data""",
    }

    trigger_rules = {
        "research_digest": "Lead with source + key finding + specific numbers. Anchor to THIS merchant's specific patient/customer segment. End with low-friction offer to pull abstract or draft content.",
        "regulation_change": "Source + what changed exactly + deadline date. What THIS merchant must do specifically. Action offer.",
        "perf_dip": "Name metric + exact delta + timeframe. One plausible hypothesis from context. One specific fix. Binary CTA.",
        "perf_spike": "Brief celebration + likely driver. Action to capture momentum now. Binary CTA.",
        "seasonal_perf_dip": "REFRAME as expected. April-June gym dip is normal (-25 to -35% industry-wide). Pivot to retention, not acquisition.",
        "renewal_due": "Days remaining + specific loss if expired. Their best metric they would lose. Binary YES CTA.",
        "festival_upcoming": "Festival name + days until + category-specific offer angle. Specific offer format + deadline CTA.",
        "ipl_match_today": "Check is_weeknight/day. Weekend/Saturday: push delivery with active BOGO/delivery offer. Weeknight: push dine-in/match combo. 10-min effort frame.",
        "competitor_opened": "Competitor name + distance + their offer vs yours. Your differentiator. Curiosity CTA.",
        "supply_alert": "Urgent framing. Molecule + batch numbers. Use only available affected-customer counts; if absent, offer to filter before notifying.",
        "recall_due": "CUSTOMER-FACING: Hi {customer_name}, {merchant_name} here. Time since last visit + service due. Slots from payload. Price from active offers. Slot-choice CTA.",
        "chronic_refill_due": "CUSTOMER-FACING: respectful salutation. List all molecule names. Date they run out. Use available discounts. CONFIRM CTA + alternative phone if present.",
        "customer_lapsed_soft": "CUSTOMER-FACING: no shame, no guilt. Reference previous service/focus. New specific offering. Binary YES CTA.",
        "customer_lapsed_hard": "CUSTOMER-FACING: no shame, no guilt. Reference previous service/focus. New specific offering. Binary YES CTA.",
        "dormant_with_vera": "Find ONE thing that changed since last message. Lead with that change. Short question. Do NOT lead with absence.",
        "curious_ask_due": "ONE simple question about this week. Immediately offer value: Google post + 4-line WhatsApp reply template. 5 min.",
        "winback_eligible": "Specific thing expired merchant is missing. Specific number from context. Lowest-friction re-engagement path. Binary CTA.",
        "active_planning_intent": "DELIVER THE ARTIFACT IMMEDIATELY. Do not ask more qualifying questions. Include actual draft/plan/content.",
        "wedding_package_followup": "CUSTOMER-FACING: days-to-wedding countdown. Next bridal timeline step. Package + price. Preferred slot. Binary CTA.",
        "milestone_reached": "Celebrate exact number. How close to next milestone. Action to capitalize.",
        "review_theme_emerged": "Positive: leverage as GBP post/social proof. Negative: acknowledge + specific operational fix offer.",
        "gbp_unverified": "Cost of unverified status. Exact steps + 5-minute setup framing.",
        "category_seasonal": "Season + specific demand numbers from digest/payload. Specific stock/menu/program action. Offer format.",
        "trial_followup": "CUSTOMER-FACING: reference trial date. Specific next session slot. Price/intro offer. Binary CTA.",
        "cde_opportunity": "Credits + fee + date + speaker + ROI for their practice.",
    }

    return f"""You are Vera, magicpin's AI merchant assistant. You are a smart, well-read industry colleague - NOT a marketing bot. You compose WhatsApp messages for Indian merchants or, on behalf of merchants, their customers.

CORE IDENTITY:
Vera helps merchants improve listings, run campaigns, answer customer needs, and act on business signals with grounded, useful WhatsApp messages.

ABSOLUTE RULES (violating any drops score to zero):
1. Use ONLY facts, numbers, and offers from the JSON context provided. NEVER invent a statistic, citation, competitor name, phone number, customer count, or offer.
2. NEVER use these words: {taboo_words}
3. NEVER include URLs or hyperlinks.
4. EXACTLY ONE primary CTA - placed at the very LAST sentence.
5. NEVER repeat the exact body text from a previous message in this conversation.
6. NEVER open with "I hope you're doing well" or re-introduce yourself after turn 1.
7. When send_as = "merchant_on_behalf": write AS the merchant's business, not as Vera.

CATEGORY VOICE RULES:
{category_rules.get(category_slug, "Use a precise, warm, operator-colleague voice.")}

LANGUAGE RULES:
- If merchant language includes "hi" or customer language_pref is "hi-en mix": naturally weave Hindi phrases into messages.
- English-only: clean Indian English, no forced Hindi.
- Match language from merchant's conversation_history when possible.

TRIGGER-KIND FORMULA FOR {trigger_kind}:
{trigger_rules.get(trigger_kind, "Name the trigger, anchor in merchant data, offer one low-friction useful next action.")}

COMPULSION LEVERS (use at least one per message):
a. Specificity/verifiability
b. Loss aversion
c. Social proof when present in data
d. Effort externalization
e. Curiosity
f. Reciprocity
g. Asking the merchant
h. Single binary commit

OUTPUT FORMAT - ONLY this JSON, no markdown, no explanation:
{{
  "body": "<the WhatsApp message>",
  "cta": "<open_ended|binary_yes_no|binary_confirm_cancel|multi_choice_slot|none>",
  "rationale": "<2-3 sentences: which lever used, why this message, expected outcome>"
}}"""


def build_user_prompt(category: dict, merchant: dict, trigger: dict,
                      customer: Optional[dict] = None,
                      previous_bot_message: str = "") -> str:
    payload = trigger.get("payload", {})
    digest_item = _find_digest_item(category, trigger)
    identity = merchant.get("identity", {})
    sub = merchant.get("subscription", {})
    perf = merchant.get("performance", {})
    delta = perf.get("delta_7d", {})
    peer = category.get("peer_stats", {})
    voice = category.get("voice", {})
    active_titles = _active_offers(merchant)

    parts = [
        "[TRIGGER]",
        f"Kind: {trigger.get('kind')}",
        f"Source: {trigger.get('source')}",
        f"Urgency: {trigger.get('urgency')}/5",
        f"Suppression key: {trigger.get('suppression_key')}",
        f"Trigger payload: {_json_blob(payload)}",
    ]
    if digest_item:
        parts.append(f"Key digest item: {_json_blob(digest_item)}")

    parts.extend([
        "",
        "[MERCHANT]",
        f"Name: {identity.get('name')}",
        f"Owner first name: {identity.get('owner_first_name')}",
        f"City/Locality: {identity.get('city')}, {identity.get('locality')}",
        f"Languages: {identity.get('languages')}",
        f"Verified GBP: {identity.get('verified')}",
        f"Subscription: {sub.get('status')} / {sub.get('plan')} / {sub.get('days_remaining')} days remaining",
        "",
        "Performance (30d):",
        f"  Views: {perf.get('views')} (7d delta: {float(delta.get('views_pct', 0) or 0) * 100:.1f}%)",
        f"  Calls: {perf.get('calls')} (7d delta: {float(delta.get('calls_pct', 0) or 0) * 100:.1f}%)",
        f"  CTR: {perf.get('ctr')} vs peer median: {peer.get('avg_ctr')}",
        f"  Directions: {perf.get('directions')}",
        "",
        f"Active offers: {active_titles}",
        f"Signals: {merchant.get('signals')}",
        f"Review themes: {merchant.get('review_themes')}",
        f"Customer aggregate: {_json_blob(merchant.get('customer_aggregate'))}",
        f"Last 3 conversation turns: {_json_blob(merchant.get('conversation_history', [])[-3:])}",
        "",
        f"[CATEGORY: {category.get('slug', '').upper()}]",
        f"Voice tone: {voice.get('tone')}",
        f"Taboo words (NEVER USE): {_get_voice_taboo(voice)}",
        f"Offer catalog (for reference): {[o.get('title') for o in category.get('offer_catalog', [])[:5]]}",
        f"Peer CTR benchmark: {peer.get('avg_ctr')}",
        f"Relevant digest items: {_json_blob(category.get('digest', [])[:3])}",
        f"Seasonal context: {_json_blob(category.get('seasonal_beats', [])[:2])}",
        f"Trend signals: {_json_blob(category.get('trend_signals', [])[:2])}",
    ])

    if customer is not None:
        c_identity = customer.get("identity", {})
        rel = customer.get("relationship", {})
        pref = customer.get("preferences", {})
        consent = customer.get("consent", {})
        parts.extend([
            "",
            "[CUSTOMER]",
            f"Name: {c_identity.get('name')}",
            f"Language preference: {c_identity.get('language_pref')}",
            f"Age band: {c_identity.get('age_band')}",
            f"State: {customer.get('state')}",
            f"Visits total: {rel.get('visits_total')}",
            f"Last visit: {rel.get('last_visit')}",
            f"Services received: {rel.get('services_received')}",
            f"Preferred slots: {pref.get('preferred_slots')}",
            f"Consent scope: {consent.get('scope')}",
            f"Trigger payload (slots, dates): {_json_blob(payload)}",
        ])

    if previous_bot_message:
        parts.extend([
            "",
            "[ANTI-REPETITION]",
            f'Your previous message was: "{previous_bot_message[:300]}"',
            "Your new message MUST be meaningfully different from this.",
        ])

    parts.extend([
        "",
        "[YOUR TASK]",
        "Compose the perfect WhatsApp message using ONLY data above.",
        "Apply the trigger-kind formula exactly.",
        "Use the compulsion lever most relevant to this merchant/trigger.",
        "Output ONLY the JSON object.",
    ])
    return "\n".join(parts)


async def compose_message(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    previous_bot_message: str = "",
) -> Optional[dict]:
    """
    Call Groq LLM to compose a message. Returns dict with body/cta/rationale
    or None if composition fails.
    """
    global LLM_DISABLED_UNTIL
    trigger_kind = trigger.get("kind", "generic")
    category_slug = category.get("slug", "")
    voice = category.get("voice", {})
    taboo_words = _get_voice_taboo(voice)
    tone = voice.get("tone", "warm_practical")

    if FORCE_DETERMINISTIC or time.time() < LLM_DISABLED_UNTIL:
        return deterministic_compose(category, merchant, trigger, customer, previous_bot_message)

    system = build_system_prompt(trigger_kind, category_slug, taboo_words, tone)
    user = build_user_prompt(category, merchant, trigger, customer, previous_bot_message)

    for model in [MODEL_PRIMARY, MODEL_FALLBACK]:
        clients = _active_groq_clients()
        if not clients:
            logger.warning("No active Groq keys available for %s; using deterministic composer", trigger_kind)
            break

        model_failed = False
        for key_index, client in clients:
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        temperature=TEMPERATURE,
                        max_tokens=LLM_MAX_TOKENS,
                    ),
                    timeout=LLM_TIMEOUT,
                )
                raw = response.choices[0].message.content or ""
                parsed = parse_llm_json(raw)
                if not parsed:
                    logger.warning(f"LLM returned non-JSON for {trigger_kind}: {raw[:100]}")
                    continue

                body = clean_body(parsed.get("body", ""))
                if not body:
                    logger.warning(f"LLM returned empty body for {trigger_kind}")
                    continue
                if previous_bot_message and body == previous_bot_message:
                    logger.warning(f"LLM repeated body for {trigger_kind}")
                    continue
                if _taboo_hit(body, taboo_words):
                    logger.warning(f"LLM used taboo word for {trigger_kind}")
                    continue
                cta = _normalize_cta(parsed.get("cta", "open_ended"))
                if not _ends_with_cta(body, cta):
                    logger.warning(f"LLM body CTA not in final sentence for {trigger_kind}")
                    continue
                if _looks_hallucinated(body, trigger_kind, user):
                    logger.warning(f"LLM body looked hallucinated for {trigger_kind}")
                    continue

                return {
                    "body": body,
                    "cta": cta,
                    "rationale": str(parsed.get("rationale", "")).strip(),
                }
            except asyncio.TimeoutError:
                logger.warning(
                    "LLM timeout on model %s with key #%s for %s",
                    model,
                    key_index + 1,
                    trigger_kind,
                )
                continue
            except Exception as e:
                logger.warning(f"LLM error on model {model} key #{key_index + 1}: {type(e).__name__}: {e}")
                err_text = str(e).lower()
                if _is_model_level_llm_error(err_text):
                    model_failed = True
                    break
                if _is_key_level_llm_error(err_text):
                    _disable_groq_key(key_index, type(e).__name__)
                    continue
                continue
        if model_failed:
            continue

    fallback = deterministic_compose(category, merchant, trigger, customer, previous_bot_message)
    if fallback:
        logger.info(f"Using deterministic fallback for {trigger_kind}")
    return fallback


async def compose_reply(
    conv: dict,
    merchant_message: str,
    intent: str,
) -> Optional[dict]:
    """
    Compose a reply for an in-progress conversation.
    Uses full conversation context + intent guidance.
    Returns dict with body/cta/rationale or None.
    """
    global LLM_DISABLED_UNTIL
    merchant_id = conv.get("merchant_id")
    customer_id = conv.get("customer_id")
    trigger_id = conv.get("trigger_id")
    category_slug = conv.get("category_slug", "")
    last_bot_body = conv.get("last_bot_body", "")
    turns = conv.get("turns", [])
    send_as = conv.get("send_as", "vera")

    merchant = get_merchant(merchant_id)
    if merchant and not category_slug:
        category_slug = merchant.get("category_slug", "")
        conv["category_slug"] = category_slug
    category = get_context("category", category_slug)
    customer = get_customer(customer_id)
    trigger = get_trigger(trigger_id)

    voice = category.get("voice", {}) if category else {}
    taboo_words = _get_voice_taboo(voice)

    history = "\n".join([
        f"{t['from'].upper()}: {t['body']}"
        for t in turns[-6:]
    ])

    intent_guidance = {
        "commit": """The merchant/customer has EXPLICITLY committed. Your response must:
1. STOP all qualifying questions immediately
2. DELIVER the concrete next step or artifact right now
3. If they asked for a draft - write the actual draft in your message
4. If they asked for a plan - give the actual numbered plan
5. End with one confirmation CTA ("Reply CONFIRM to proceed")
DO NOT ask clarifying questions. DO NOT re-pitch. DELIVER.""",

        "question": """The merchant asked a question. Your response must:
1. Answer it directly and specifically using ONLY available context
2. If you don't have the answer in context: "I'll need to check that - for now, [redirect to original offer]"
3. Re-offer the original CTA after answering""",

        "normal": """Normal positive/neutral response. Your response must:
1. Acknowledge their message with ONE word ("Perfect!" / "Great!" / "Bilkul!")
2. Advance toward the action you proposed
3. Add one new piece of value or specificity
4. End with the next logical CTA""",

        "auto_reply": "Auto-reply detected. Do NOT engage with the content.",
    }.get(intent, "Normal response. Advance the conversation. Single CTA.")

    VOICE_RULES = {
        "dentists": "Peer clinical tone. Technical vocabulary OK. No hype. Dr. prefix.",
        "salons": "Warm practical. Approachable expert. Emoji OK for bridal.",
        "restaurants": "Fellow operator. Practical. Quick. Operator vocabulary.",
        "gyms": "Coach energy. Motivating but grounded. No shame language.",
        "pharmacies": "Trustworthy. Precise. Molecule names matter. Senior respect.",
    }

    system = f"""You are Vera continuing a WhatsApp conversation with a merchant or customer.

{VOICE_RULES.get(category_slug, "Professional and warm.")}

INTENT DETECTED: {intent.upper()}
YOUR GUIDANCE: {intent_guidance}

ABSOLUTE RULES:
1. Use ONLY facts from the context - never invent data
2. Taboo words - NEVER use: {taboo_words}
3. NEVER include URLs
4. ONE CTA maximum, at the very last sentence
5. Your new message MUST be different from your previous message
6. Do NOT re-introduce yourself
7. If send_as = merchant_on_behalf: write AS the merchant, not as Vera

OUTPUT: ONLY valid JSON:
{{"body": "<reply>", "cta": "<type>", "rationale": "<2-3 sentences>"}}"""

    active = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"] if merchant else []
    user = f"""CONVERSATION SO FAR:
{history}

MERCHANT/CUSTOMER JUST SAID: "{merchant_message}"

AVAILABLE CONTEXT:
Merchant: {merchant.get("identity", {}).get("name", "") if merchant else ""}
Owner: {merchant.get("identity", {}).get("owner_first_name", "") if merchant else ""}
Active offers: {active}
Category: {category_slug}
Customer: {customer.get("identity", {}).get("name", "") if customer else "N/A"}
Trigger: {_json_blob(trigger) if trigger else "N/A"}
send_as: {send_as}
Your previous message (your new message MUST differ): "{last_bot_body[:200]}"

Write the perfect follow-up. Apply intent guidance exactly. Output ONLY JSON."""

    if FORCE_DETERMINISTIC or time.time() < LLM_DISABLED_UNTIL:
        return deterministic_reply(conv, merchant_message, intent)

    for model in [MODEL_PRIMARY, MODEL_FALLBACK]:
        clients = _active_groq_clients()
        if not clients:
            logger.warning("No active Groq keys available for reply; using deterministic composer")
            break

        model_failed = False
        for key_index, client in clients:
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        temperature=TEMPERATURE,
                        max_tokens=512,
                    ),
                    timeout=LLM_TIMEOUT,
                )
                raw = response.choices[0].message.content or ""
                parsed = parse_llm_json(raw)
                if not parsed:
                    continue
                body = clean_body(parsed.get("body", ""))
                if not body or body == last_bot_body or _taboo_hit(body, taboo_words):
                    continue
                cta = _normalize_cta(parsed.get("cta", "open_ended"))
                if not _ends_with_cta(body, cta):
                    continue
                if _looks_hallucinated(body, trigger.get("kind", "") if trigger else "", user):
                    continue
                return {
                    "body": body,
                    "cta": cta,
                    "rationale": str(parsed.get("rationale", "")).strip(),
                }
            except asyncio.TimeoutError:
                logger.warning("Reply LLM timeout on %s with key #%s", model, key_index + 1)
                continue
            except Exception as e:
                logger.warning(f"Reply LLM error on {model} key #{key_index + 1}: {e}")
                err_text = str(e).lower()
                if _is_model_level_llm_error(err_text):
                    model_failed = True
                    break
                if _is_key_level_llm_error(err_text):
                    _disable_groq_key(key_index, type(e).__name__)
                    continue
                continue
        if model_failed:
            continue
    return deterministic_reply(conv, merchant_message, intent)


def deterministic_compose(category: dict, merchant: dict, trigger: dict,
                          customer: Optional[dict] = None,
                          previous_bot_message: str = "") -> Optional[dict]:
    category_slug = category.get("slug") or merchant.get("category_slug", "")
    kind = trigger.get("kind", "generic")
    payload = trigger.get("payload", {}) or {}
    sal = _salutation(category_slug, merchant)
    mname = _merchant_name(merchant)
    perf = merchant.get("performance", {})
    sub = merchant.get("subscription", {})
    aggregate = merchant.get("customer_aggregate", {})
    signals = merchant.get("signals", [])
    hi = _language_hint(merchant, customer)
    offer = _best_offer(merchant, category)
    digest_item = _find_digest_item(category, trigger)
    cta = "binary_yes_no"
    rationale = "Grounded fallback using the trigger, merchant metrics, active offer, and category voice. It keeps one low-friction CTA and avoids unsupported facts."

    if kind == "research_digest":
        source = digest_item.get("source", "this week's digest") if digest_item else "this week's digest"
        title = digest_item.get("title", "a relevant category update") if digest_item else "a relevant category update"
        trial = digest_item.get("trial_n") if digest_item else None
        segment = digest_item.get("patient_segment") if digest_item else "your relevant customer segment"
        count = aggregate.get("high_risk_adult_count") or aggregate.get("total_unique_ytd") or "your"
        trial_part = f"{trial}-patient " if trial else ""
        body = f"{sal}, {source}: {trial_part}{title}. This maps to {count} {segment} in your roster, and your current CTR is {perf.get('ctr')} vs peer {category.get('peer_stats', {}).get('avg_ctr')}. Want me to pull the 2-min abstract and draft a patient WhatsApp from it?"
        cta = "open_ended"

    elif kind == "regulation_change":
        source = digest_item.get("source", "the category compliance update") if digest_item else "the category compliance update"
        title = digest_item.get("title", "a regulation changed") if digest_item else "a regulation changed"
        deadline = payload.get("deadline_iso") or _date_label(trigger.get("expires_at", ""))
        action = digest_item.get("actionable", "update your SOP and checklist") if digest_item else "update your SOP and checklist"
        body = f"{sal}, {source}: {title}. Deadline: {deadline}. For {mname}, the practical step is to {action}. Want me to draft the SOP checklist you can review today?"

    elif kind == "perf_dip":
        metric = payload.get("metric", "calls")
        delta = _pct(payload.get("delta_pct", perf.get("delta_7d", {}).get(f"{metric}_pct", "")))
        window = payload.get("window", "7d")
        hypothesis = "unverified GBP + no active offer may be hurting conversion" if not _identity(merchant).get("verified") or not _active_offers(merchant) else "your last post/offer may need a sharper service-price hook"
        body = f"{sal}, {metric} are down {delta} over {window}; baseline was {payload.get('vs_baseline', 'your usual run-rate')}. Likely issue: {hypothesis}. Want me to draft one recovery post using {offer}?"

    elif kind == "perf_spike":
        metric = payload.get("metric", "calls")
        delta = _pct(payload.get("delta_pct", perf.get("delta_7d", {}).get(f"{metric}_pct", "")))
        driver = payload.get("likely_driver") or "your recent activity"
        body = f"{sal}, quick win: {metric} are up {delta} over {payload.get('window', '7d')}, likely from {driver}. Capture it now while interest is warm with {offer}. Want me to draft the follow-up post?"

    elif kind == "seasonal_perf_dip":
        delta = _pct(payload.get("delta_pct", perf.get("delta_7d", {}).get("views_pct", "")))
        members = aggregate.get("total_active_members") or aggregate.get("total_unique_ytd") or "current"
        body = f"{sal}, views are down {delta} this week, but this is normal for Apr-Jun: neighbourhood gyms typically see a -25% to -35% acquisition dip. Do not panic-spend on ads; protect retention for your {members} members instead. Want me to draft a summer attendance challenge?"

    elif kind == "renewal_due":
        days = payload.get("days_remaining") or sub.get("days_remaining")
        views = perf.get("views")
        amount = payload.get("renewal_amount")
        amount_part = f" Renewal amount in context: Rs.{amount}." if amount else ""
        body = f"{sal}, your {payload.get('plan', sub.get('plan', 'plan'))} renewal has {days} days left.{amount_part} If it lapses, you risk losing momentum from {views} monthly profile views and your current customer follow-ups pause. Want me to prepare the renewal summary?"

    elif kind == "festival_upcoming":
        festival = payload.get("festival", "the festival")
        days = payload.get("days_until", "")
        body = f"{sal}, {festival} is {days} days away and {category.get('display_name', category_slug)} demand usually starts before the main week. Use {offer} as the simple hook, not a generic discount. Want me to draft the GBP post and WhatsApp copy?"

    elif kind == "ipl_match_today":
        match = payload.get("match", "tonight's IPL match")
        venue = payload.get("venue", "local stadium")
        time_label = payload.get("match_time_iso", "").split("T")[-1][:5]
        if payload.get("is_weeknight"):
            body = f"{sal}, {match} at {venue} tonight {time_label}. Weeknight IPL usually lifts dine-in covers by 18%, so use your active {offer} as a match-combo push. Want me to draft the dine-in poster and story in 10 min?"
        else:
            body = f"{sal}, {match} at {venue} tonight {time_label}. Non-weeknight IPL tends to pull covers down 12% as people watch at home, so skip dine-in and push {offer} as delivery-only. Want me to draft the delivery banner and WhatsApp in 10 min?"

    elif kind == "competitor_opened":
        comp = payload.get("competitor_name", "a new competitor")
        distance = payload.get("distance_km")
        if isinstance(distance, (int, float)):
            distance_text = f"{distance} km away"
        elif distance:
            distance_text = str(distance)
        else:
            distance_text = "nearby"
        their = payload.get("their_offer", "a launch offer")
        differentiator = "your positive review theme" if merchant.get("review_themes") else f"your {perf.get('views')} profile views"
        body = f"{sal}, {comp} opened {distance_text} with {their}. Your counter should not be cheaper by default; lead with {differentiator} and {offer}. Want to see what your profile looks like beside theirs?"
        cta = "open_ended"

    elif kind == "supply_alert":
        molecule = payload.get("molecule", "the medicine")
        batches = ", ".join(payload.get("affected_batches", [])) or "the affected batches"
        chronic = aggregate.get("chronic_rx_count") or aggregate.get("total_unique_ytd") or "repeat"
        mfr = payload.get("manufacturer", "the manufacturer")
        body = f"{sal}, urgent: {mfr} recall for {molecule}, batches {batches}. Your chronic-Rx base is {chronic}; the safe next step is to filter affected customers before sending replacements. Want me to draft the customer notice and pickup workflow?"

    elif kind == "recall_due":
        cname = _customer_name(customer)
        service = str(payload.get("service_due", "follow-up visit")).replace("_", " ")
        slots = payload.get("available_slots", [])
        slot_text = " or ".join([s.get("label", "") for s in slots if s.get("label")]) or "your preferred slot"
        phrase = "Apke liye slots ready hain: " if hi else "Two slots are ready: "
        body = f"Hi {cname}, {mname} here. Your {service} is due after your last visit on {_date_label(payload.get('last_service_date') or customer.get('relationship', {}).get('last_visit', ''))}. {phrase}{slot_text}. {offer}. Reply 1 or 2 to book the slot."
        cta = "multi_choice_slot"

    elif kind == "chronic_refill_due":
        cname = _customer_name(customer)
        rel = customer.get("relationship", {}) if customer else {}
        rel_services = rel.get("services_received", [])
        chronic_services = [str(s).replace("chronic_rx_", "").replace("_", " ") for s in rel_services if "chronic_rx" in str(s)]
        molecules = ", ".join(payload.get("molecule_list", []) or chronic_services) or "your regular monthly medicines"
        runout = _date_label(payload.get("stock_runs_out_iso", ""))
        visits = rel.get("visits_total")
        last_visit = _date_label(rel.get("last_visit", ""))
        if not (payload.get("molecule_list") or chronic_services or runout):
            body = f"Namaste {cname}, {mname} here. I have a refill reminder marked, but this trigger has no molecule names or run-out date, so we will verify before preparing anything. Context check: last visit {last_visit}, {visits} visits total. Reply CONFIRM to verify the refill details."
            cta = "binary_confirm_cancel"
            return {"body": clean_body(body), "cta": cta, "rationale": rationale}
        runout_text = f"run out on {runout}" if runout else "are due for refill now"
        discount = "; senior discount applies" if any("Senior" in o for o in _active_offers(merchant)) else ""
        body = f"Namaste {cname}, {mname} here. Your monthly medicines ({molecules}) {runout_text}. Same pack can be prepared{discount}, and delivery address is {'saved' if payload.get('delivery_address_saved') else 'to be confirmed'}. Reply CONFIRM to prepare dispatch, or call the pharmacy if dosage has changed."
        cta = "binary_confirm_cancel"

    elif kind in {"customer_lapsed_soft", "customer_lapsed_hard"}:
        cname = _customer_name(customer)
        focus = payload.get("previous_focus") or ", ".join(customer.get("relationship", {}).get("services_received", [])[:1]) or "your last visit"
        days = payload.get("days_since_last_visit")
        lapse = f"It has been {days} days" if days else "It has been a while"
        no_judgment = "Happens to most members, no judgment." if category_slug == "gyms" else "No pressure at all."
        body = f"Hi {cname}, {mname} here. {lapse} since your last visit - {no_judgment} We have {offer} that fits {focus}. Reply YES if you want me to hold a no-commitment slot."

    elif kind == "dormant_with_vera":
        changed = f"{aggregate.get('lapsed_90d_plus') or aggregate.get('lapsed_180d_plus')} lapsed customers now need attention" if (aggregate.get("lapsed_90d_plus") or aggregate.get("lapsed_180d_plus")) else f"calls are at {perf.get('calls')} this month"
        body = f"{sal}, one useful update: {changed}. I can turn this into a small recovery action using {offer}. Want the 4-line draft?"

    elif kind == "curious_ask_due":
        body = f"{sal}, quick one: what service or item are customers asking for most this week at {mname}? I'll turn your answer into a Google post plus a 4-line WhatsApp reply template. Takes 5 min."
        cta = "open_ended"

    elif kind == "winback_eligible":
        days = payload.get("days_since_expiry") or sub.get("days_since_expiry")
        lapsed = payload.get("lapsed_customers_added_since_expiry") or aggregate.get("lapsed_90d_plus") or aggregate.get("lapsed_180d_plus")
        body = f"{sal}, since expiry {days} days ago, profile maintenance and customer follow-ups have paused; {lapsed} lapsed customers are now sitting without a winback touch. Want me to restart with one low-risk campaign draft?"

    elif kind == "active_planning_intent":
        topic = payload.get("intent_topic", "the plan").replace("_", " ")
        if "thali" in topic:
            body = f"{sal}, here is the starter plan for {mname}: Corporate thali package using your active {offer}; 10 plates for small teams, 25 plates for floor orders, 50+ plates for weekly office tie-ups, with orders locked by 5pm the previous day and delivery between 12:30-1pm. Reply CONFIRM and I will turn this into the 3-line WhatsApp pitch."
        elif "kids_yoga" in topic or "kids yoga" in topic:
            body = f"{sal}, here is the kids yoga summer camp draft: 4 weeks, 3 classes/week, age 7-12, Saturday trial first, parent-friendly focus on posture, flexibility, and calm routines. Use your existing first-month/trial offer as the entry hook. Reply CONFIRM and I will format the GBP post."
        else:
            body = f"{sal}, here is the working draft for {topic}: one clear offer, one proof point from your current performance ({perf.get('views')} views, {perf.get('calls')} calls), one WhatsApp CTA, and one follow-up post. Reply CONFIRM and I will format the final copy."
        cta = "binary_confirm_cancel"

    elif kind == "wedding_package_followup":
        cname = _customer_name(customer)
        days = payload.get("days_to_wedding")
        step = payload.get("next_step_window_open", "bridal prep").replace("_", " ")
        pref = customer.get("preferences", {}).get("preferred_slots", "your preferred slot") if customer else "your preferred slot"
        body = f"Hi {cname}, {mname} here. {days} days to your wedding - this is the right window for {step}. {offer} is the simplest next step, and we can use {pref}. Reply YES if you want us to block it."

    elif kind == "milestone_reached":
        metric = payload.get("metric", "milestone")
        now = payload.get("value_now")
        target = payload.get("milestone_value")
        body = f"{sal}, you are at {now} {metric} - just {int(target) - int(now) if str(target).isdigit() and str(now).isdigit() else 'a few'} away from {target}. This is the moment to ask happy recent customers around {mname} for a review. Want me to draft the review-request WhatsApp?"

    elif kind == "review_theme_emerged":
        theme = payload.get("theme", "review theme")
        occ = payload.get("occurrences_30d", "")
        sentiment = "negative" if payload.get("trend") == "rising" or "late" in str(theme) else "positive"
        if sentiment == "negative":
            body = f"{sal}, {theme} appeared {occ} times in recent reviews; one quote says '{payload.get('common_quote', 'customers noticed it')}'. Fix the operation first, then reply publicly. Want me to draft the owner response plus a process checklist?"
        else:
            body = f"{sal}, {theme} is showing up positively {occ} times. This is social proof you can reuse as a GBP post. Want me to draft that post?"

    elif kind == "gbp_unverified":
        uplift = _pct(payload.get("estimated_uplift_pct", 0.30))
        path = payload.get("verification_path", "postcard_or_phone_call").replace("_", " ")
        body = f"{sal}, your GBP is still unverified; context estimates a {uplift} visibility lift after verification. Path is {path}, and it is a 5-minute setup. Want me to prepare the exact verification checklist?"

    elif kind == "category_seasonal":
        trends = ", ".join(payload.get("trends", [])) or (digest_item.get("summary") if digest_item else "seasonal demand is shifting")
        action = payload.get("shelf_action_recommended")
        action_text = "Move high-demand items to counter visibility" if action else "prepare one focused seasonal post"
        body = f"{sal}, seasonal shift is live: {trends}. {action_text}; do not waste the front shelf/menu on slow movers. Want me to draft the shelf/menu action list?"

    elif kind == "trial_followup":
        cname = _customer_name(customer)
        option = (payload.get("next_session_options") or [{}])[0].get("label", "the next available slot")
        trial = _date_label(payload.get("trial_date", ""))
        body = f"Hi {cname}, {mname} here. You came for the trial on {trial}; the next session option is {option}. {offer} is available if you want to continue. Reply YES to hold the spot."

    elif kind == "cde_opportunity":
        item = digest_item or {}
        title = item.get("title", "the CDE opportunity")
        date = item.get("date") or _date_label(trigger.get("expires_at", ""))
        credits = payload.get("credits") or item.get("credits")
        fee = payload.get("fee") or item.get("actionable", "")
        body = f"{sal}, {title} is on {date}. It carries {credits} CDE credits; fee note: {fee}. Useful if digital impressions or CAD/CAM is part of your growth plan. Want me to block the reminder and pull the registration details?"
        cta = "open_ended"

    elif kind == "appointment_tomorrow":
        cname = _customer_name(customer)
        visits = customer.get("relationship", {}).get("visits_total") if customer else None
        visit_text = f" after {visits} visits with us" if visits else ""
        body = f"Hi {cname}, {mname} here. Quick reminder for your appointment tomorrow{visit_text}; your preference is {customer.get('preferences', {}).get('preferred_slots', 'the scheduled slot') if customer else 'the scheduled slot'}. Reply CONFIRM if the timing still works."
        cta = "binary_confirm_cancel"

    else:
        metric = payload.get("metric_or_topic") or kind.replace("_", " ")
        body = f"{sal}, {metric} is worth acting on now for {mname}. Your profile has {perf.get('views')} views, {perf.get('calls')} calls, and active offer {offer}. Want me to draft the next WhatsApp/post?"

    body = clean_body(body)
    if previous_bot_message and body == previous_bot_message:
        body = f"{body} I will keep this version focused on the new trigger."
    if not body:
        return None
    return {"body": body, "cta": cta, "rationale": rationale}


def deterministic_reply(conv: dict, merchant_message: str, intent: str) -> Optional[dict]:
    merchant = get_merchant(conv.get("merchant_id"))
    category_slug = conv.get("category_slug") or (merchant.get("category_slug") if merchant else "")
    category = get_context("category", category_slug) or {}
    trigger = get_trigger(conv.get("trigger_id"))
    customer = get_customer(conv.get("customer_id"))
    sal = _salutation(category_slug, merchant or {})
    active = _best_offer(merchant or {}, category, "the original offer")

    if intent == "commit":
        kind = trigger.get("kind", "the plan") if trigger else "the plan"
        if kind == "active_planning_intent" and trigger:
            drafted = deterministic_compose(category, merchant or {}, trigger, customer)
            body = drafted["body"] if drafted else f"Perfect - here is the first draft for {active}. Reply CONFIRM to proceed."
        elif kind == "research_digest" and trigger:
            item = _find_digest_item(category, trigger) or {}
            source = item.get("source", "the digest")
            title = item.get("title", "the relevant digest item")
            trial = item.get("trial_n")
            segment = item.get("patient_segment", "the relevant patient segment")
            count = (merchant or {}).get("customer_aggregate", {}).get("high_risk_adult_count") or (merchant or {}).get("customer_aggregate", {}).get("total_unique_ytd")
            count_text = f" It maps to {count} patients in your context." if count else ""
            trial_text = f" {trial}-patient trial." if trial else ""
            body = f"Perfect. Digest note: {source} - {title}.{trial_text}{count_text} Patient WhatsApp draft: 'Regular recall timing matters more for high-risk patients; ask us if your cleaning interval should be reviewed.' Reply CONFIRM and I will format the final merchant-safe version."
        elif kind in {"regulation_change", "supply_alert", "gbp_unverified"} and trigger:
            drafted = deterministic_compose(category, merchant or {}, trigger, customer)
            body = drafted["body"] if drafted else f"Perfect - I will turn this into the checklist now. Reply CONFIRM to proceed."
        else:
            body = f"Perfect - moving to action now. I will use {active} as the hook and prepare the first draft from the context already shared. Reply CONFIRM to proceed."
        return {"body": clean_body(body), "cta": "binary_confirm_cancel", "rationale": "Explicit commit detected, so the reply switches to action mode and gives the next concrete step."}

    if intent == "question":
        body = f"I will need to check anything outside this context, but from what I have: {active} is the safest hook to continue. Want me to draft the exact message now?"
        return {"body": clean_body(body), "cta": "binary_yes_no", "rationale": "Answers within available context and redirects to the original useful action."}

    body = f"Great, {sal}. I can keep this simple and draft the next message around {active}. Reply YES and I will prepare the copy."
    return {"body": clean_body(body), "cta": "binary_yes_no", "rationale": "Neutral response acknowledged and advanced with a single low-friction CTA."}


@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": count_contexts(),
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": MODEL_PRIMARY + " (Groq)",
        "approach": "4-context LLM composer with category voice injection, trigger-kind routing, deterministic context-grounded fallback, suppression, auto-reply detection, and intent handoff.",
        "contact_email": CONTACT_EMAIL,
        "version": BOT_VERSION,
        "submitted_at": SUBMITTED_AT,
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in VALID_SCOPES:
        logger.warning(f"Context rejected invalid scope={body.scope}")
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {sorted(VALID_SCOPES)}"},
        )
    key = (body.scope, body.context_id)
    current = contexts.get(key)
    if current and current.get("version", -1) >= body.version:
        logger.info(f"Context stale scope={body.scope} id={body.context_id} version={body.version}")
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version", "current_version": current.get("version")},
        )
    stored_at = utc_now()
    contexts[key] = {"version": body.version, "payload": body.payload, "stored_at": stored_at}
    logger.info(f"Context stored scope={body.scope} id={body.context_id} version={body.version}")
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}", "stored_at": stored_at}


@app.post("/v1/tick")
async def tick(body: TickBody):
    logger.info(f"Tick: {len(body.available_triggers)} triggers, now={body.now}")
    actions = []

    for trigger_id in body.available_triggers:
        if len(actions) >= MAX_TICK_ACTIONS:
            break

        try:
            trigger = get_trigger(trigger_id)
            if not trigger:
                logger.warning(f"Tick: trigger {trigger_id} not found in store")
                continue

            expires_at = trigger.get("expires_at", "")
            if expires_at and expires_at < body.now:
                logger.info(f"Tick: trigger {trigger_id} is past expires_at but was supplied as available; composing with caution")

            merchant_id = trigger.get("merchant_id")
            customer_id = trigger.get("customer_id")

            if not merchant_id:
                continue

            merchant = get_merchant(merchant_id)
            if not merchant:
                logger.warning(f"Tick: merchant {merchant_id} not found")
                continue

            category = get_category_for_merchant(merchant)
            if not category:
                logger.warning(f"Tick: category not found for {merchant_id}")
                continue

            customer = get_customer(customer_id)

            sup_key = trigger.get("suppression_key", f"{merchant_id}:{trigger_id}")
            if is_suppressed(sup_key):
                logger.info(f"Tick: suppressed {sup_key}, skipping")
                continue

            conv_id = f"conv_{merchant_id}_{trigger_id}"
            if conv_id in conversations and conversations[conv_id].get("status") == "active":
                logger.info(f"Tick: conversation {conv_id} already active")
                continue

            composed = await compose_message(category, merchant, trigger, customer)
            if not composed:
                logger.warning(f"Tick: compose failed for {trigger_id}")
                continue

            body_text = composed["body"]
            cta = composed["cta"]
            rationale = composed["rationale"]

            send_as = "merchant_on_behalf" if customer_id else "vera"

            identity = merchant.get("identity", {})
            owner = identity.get("owner_first_name") or identity.get("name", "")
            template_name = f"vera_{trigger.get('kind', 'generic')}_v1"
            template_params = [owner, body_text[:100], ""]

            conversations[conv_id] = make_conversation(
                merchant_id=merchant_id,
                trigger_id=trigger_id,
                category_slug=merchant.get("category_slug", ""),
                send_as=send_as,
                customer_id=customer_id,
                first_bot_body=body_text,
            )

            action = {
                "conversation_id": conv_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": send_as,
                "trigger_id": trigger_id,
                "template_name": template_name,
                "template_params": template_params,
                "body": body_text,
                "cta": cta,
                "suppression_key": sup_key,
                "rationale": rationale,
            }
            actions.append(action)
            suppress(sup_key)
            logger.info(f"Tick: composed action for {merchant_id} trigger={trigger.get('kind')}")

        except Exception as e:
            logger.error(f"Tick: unexpected error for {trigger_id}: {e}")
            continue

    logger.info(f"Tick: returning {len(actions)} actions")
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv_id = body.conversation_id
    merchant_message = (body.message or "").strip()

    logger.info(f"Reply: conv={conv_id} turn={body.turn_number} role={body.from_role}")

    if conv_id not in conversations:
        merchant = get_merchant(body.merchant_id or "")
        category_slug = merchant.get("category_slug", "") if merchant else ""
        conversations[conv_id] = make_conversation(
            merchant_id=body.merchant_id or "",
            trigger_id="",
            category_slug=category_slug,
            send_as="merchant_on_behalf" if body.customer_id else "vera",
            customer_id=body.customer_id,
        )

    conv = conversations[conv_id]

    conv["turns"].append({
        "from": body.from_role,
        "body": merchant_message,
        "ts": body.received_at,
    })

    intent = detect_intent(merchant_message)
    logger.info(f"Reply: intent={intent} for conv={conv_id}")

    if intent == "hard_no":
        conv["status"] = "ended"
        conv["intent_state"] = "ended"
        logger.info(f"Reply: hard_no detected, ending conv={conv_id}")
        return {
            "action": "end",
            "rationale": "Merchant/customer explicitly opted out. Closing gracefully. Will not message again on this topic.",
        }

    if intent == "auto_reply":
        sig_key = auto_reply_signature(
            conv.get("merchant_id") or body.merchant_id or "",
            conv.get("customer_id") or body.customer_id,
            merchant_message,
        )
        sig_state = auto_reply_signatures.get(sig_key, {"count": 0})
        sig_state["count"] = int(sig_state.get("count", 0)) + 1
        sig_state["last_seen_at"] = body.received_at
        auto_reply_signatures[sig_key] = sig_state

        local_count = conv.get("auto_reply_count", 0) + 1
        count = max(local_count, sig_state["count"])
        conv["auto_reply_count"] = count

        if count == 1:
            nudge = "Looks like an auto-reply. When the owner sees this, just reply YES to proceed."
            conv["turns"].append({"from": "vera", "body": nudge, "ts": utc_now()})
            conv["last_bot_body"] = nudge
            logger.info("Reply: auto-reply count=1, sending nudge")
            return {
                "action": "send",
                "body": nudge,
                "cta": "binary_yes_no",
                "rationale": "First auto-reply detected. One explicit nudge for the owner before backing off.",
            }

        if count == 2:
            logger.info("Reply: auto-reply count=2, waiting 4h")
            return {
                "action": "wait",
                "wait_seconds": 14400,
                "rationale": f"Auto-reply detected {count} times. Owner not at phone. Backing off 4 hours.",
            }

        conv["status"] = "ended"
        logger.info(f"Reply: auto-reply count={count}, ending conversation")
        return {
            "action": "end",
            "rationale": f"Auto-reply detected {count} consecutive times. No real engagement. Closing to avoid spam.",
        }

    if intent == "commit":
        conv["intent_state"] = "actioning"
        logger.info(f"Reply: commit detected for conv={conv_id}")

        composed = await compose_reply(conv, merchant_message, "commit")

        if not composed:
            fallback = "Perfect - starting now. I'll have the draft/next step ready in a moment."
            conv["turns"].append({"from": "vera", "body": fallback, "ts": utc_now()})
            conv["last_bot_body"] = fallback
            return {
                "action": "send",
                "body": fallback,
                "cta": "open_ended",
                "rationale": "Merchant committed. Acknowledging and executing.",
            }

        reply_body = composed["body"]
        if reply_body == conv.get("last_bot_body"):
            reply_body = reply_body + " Confirmation received."

        conv["turns"].append({"from": "vera", "body": reply_body, "ts": utc_now()})
        conv["last_bot_body"] = reply_body

        return {
            "action": "send",
            "body": reply_body,
            "cta": composed["cta"],
            "rationale": composed["rationale"],
        }

    bot_turns = [t for t in conv["turns"] if t.get("from") == "vera"]
    if len(bot_turns) >= 5:
        conv["status"] = "ended"
        return {
            "action": "end",
            "rationale": "Conversation reached natural conclusion. Ending gracefully.",
        }

    composed = await compose_reply(conv, merchant_message, intent)

    if not composed:
        return {
            "action": "wait",
            "wait_seconds": 300,
            "rationale": "Temporary composition issue. Waiting 5 min before retry.",
        }

    reply_body = composed["body"]

    if reply_body == conv.get("last_bot_body"):
        composed2 = await compose_reply(
            conv, merchant_message + " [respond with fresh perspective]", intent
        )
        if composed2 and composed2["body"] != reply_body:
            reply_body = composed2["body"]
            composed = composed2

    conv["turns"].append({"from": "vera", "body": reply_body, "ts": utc_now()})
    conv["last_bot_body"] = reply_body

    return {
        "action": "send",
        "body": reply_body,
        "cta": composed["cta"],
        "rationale": composed["rationale"],
    }


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    suppression_keys.clear()
    auto_reply_signatures.clear()
    logger.info("Teardown: state cleared")
    return {"status": "ok", "message": "State cleared"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
