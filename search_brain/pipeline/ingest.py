"""Built-in sample nodes so a fresh deploy returns hits and forms a visible graph.

A coherent set across a few themes (Refunds, Pricing, Support/SLA, Incidents,
Onboarding) so semantic + entity edges connect them into an explorable graph.
"""
from __future__ import annotations

from models import CreateNodeRequest


def _slug(theme: str) -> str:
    return theme.lower().replace(" & ", "-").replace(" ", "-")


def _n(question, answer, theme, origin="company") -> CreateNodeRequest:
    # Dummy handbook link so the "View source" link is visible (real sources arrive with M2 web-growth).
    return CreateNodeRequest(
        question=question, answer=answer, theme=theme, origin=origin, visibility="public",
        source_url=f"https://handbook.example.com/{_slug(theme)}",
    )


SAMPLE_NODES: list[CreateNodeRequest] = [
    # --- Refunds & Returns ---
    _n("How do we handle a late-delivery refund?",
       "For deliveries more than 48 hours late, issue a full refund automatically. "
       "Between 24 and 48 hours late, offer a 20% credit. Under 24 hours, no refund.",
       "Refunds & Returns"),
    _n("What is the return window for a physical product?",
       "Customers can return any physical product within 30 days of delivery for a full refund, "
       "provided it is unused and in original packaging.",
       "Refunds & Returns"),
    _n("Who approves a refund above the standard policy?",
       "Refunds beyond the standard policy (e.g. goodwill refunds) require support-manager approval, "
       "logged in the ticket with a reason.",
       "Refunds & Returns"),
    _n("How are refunds issued for digital products?",
       "Digital products are refundable within 14 days only if the license was not activated. "
       "Activated licenses are non-refundable.",
       "Refunds & Returns"),

    # --- Pricing ---
    _n("What is our standard pricing exception approval flow?",
       "Discounts up to 10% can be approved by an account executive. 10–25% needs sales-manager "
       "sign-off. Above 25% requires VP approval.",
       "Pricing"),
    _n("How do we handle annual-prepay discounts?",
       "Customers who prepay annually receive a 15% discount versus monthly billing. "
       "This stacks with at most one other discount.",
       "Pricing"),
    _n("Can a discount be combined with a goodwill refund?",
       "No. A pricing discount and a goodwill refund cannot both be applied to the same order — "
       "choose whichever benefits the customer more.",
       "Pricing"),

    # --- Support & SLA ---
    _n("What is our first-response SLA for support tickets?",
       "Standard tier: first response within 8 business hours. Pro tier: within 2 hours. "
       "Business tier: within 30 minutes, 24/7.",
       "Support & SLA"),
    _n("How do we escalate an unresolved support ticket?",
       "If a ticket is unresolved past its SLA, it auto-escalates to a support manager and is "
       "flagged in the daily review.",
       "Support & SLA"),
    _n("What counts as a Sev-1 versus a Sev-2 issue?",
       "Sev-1 is a full outage or data loss affecting many customers. Sev-2 is a major feature "
       "broken with a workaround available.",
       "Support & SLA"),

    # --- Incident Response ---
    _n("What is the response protocol for a Sev-1 incident?",
       "The on-call engineer acknowledges a Sev-1 within 5 minutes and posts updates every 15 "
       "minutes until resolved.",
       "Incident Response", origin="user_accredited"),
    _n("Who declares an incident and opens the incident channel?",
       "Any engineer can declare an incident. The first responder opens the incident channel and "
       "becomes incident commander until handed off.",
       "Incident Response"),
    _n("When do we write a post-incident review?",
       "Every Sev-1 and Sev-2 requires a blameless post-incident review within 3 business days, "
       "with action items tracked to completion.",
       "Incident Response"),
    _n("How do we communicate an outage to customers?",
       "Outages are posted to the public status page within 15 minutes and updated until resolved; "
       "Business-tier customers also get a direct email.",
       "Incident Response"),

    # --- Onboarding ---
    _n("How long does customer onboarding take?",
       "Standard onboarding is self-serve and takes under a day. Business-tier customers get a "
       "guided 2-week onboarding with a dedicated specialist.",
       "Onboarding"),
    _n("What does a new engineer set up on day one?",
       "On day one a new engineer gets repo access, a local dev environment, on-call shadowing, and "
       "reads the incident-response runbook.",
       "Onboarding"),
    _n("How is a new customer's data migrated in?",
       "During onboarding we import the customer's existing records via CSV or API; large migrations "
       "are scheduled with the onboarding specialist.",
       "Onboarding"),

    # --- A cross-cutting one (answer-only -> LLM fills the question) ---
    CreateNodeRequest(
        answer="Personalized PageRank scores how strongly two nodes relate in a graph by running "
               "random walks seeded at the query nodes — no training required.",
        theme="Search & Retrieval", origin="user_accredited", visibility="public",
        source_url="https://en.wikipedia.org/wiki/PageRank",
        why_created="Explain the relationship-scoring method the Brain uses.",
    ),
]
