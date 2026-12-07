"""DEMO MODE: canned, deterministic output so the UI can be shown without an API key.
These results are synthetic and are NOT produced by an LLM. Never report them as findings."""
import re

_STYLE_TEMPLATES = {
    "modular_monolith": {
        "name": "Modular monolith with relational database",
        "summary": "One deployable application split into well-separated internal modules, backed by a single relational database.",
        "components": [("Web/API application", "Handles all user-facing requests and business logic in internal modules", "Spring Boot / Django"),
                       ("Relational database", "Single source of truth with transactional guarantees", "PostgreSQL"),
                       ("Cache", "Speeds up frequent read queries", "Redis")],
        "decisions": [("deployment", "Single deployable unit behind a load balancer", "Few moving parts for a small team", "Limits independent scaling of parts"),
                      ("data_management", "One PostgreSQL database with ACID transactions", "Simple consistency for critical writes", "Database is a shared bottleneck"),
                      ("communication", "In-process calls between modules", "No network overhead", "Modules are coupled at deployment time"),
                      ("scaling", "Scale by running more identical application instances", "Straightforward horizontal scaling of the whole app", "Cannot scale hot paths separately"),
                      ("security", "Central authentication and role checks", "One place to enforce access control", "Larger blast radius if compromised"),
                      ("resilience", "Database replication and automated backups", "Supports recovery objectives", "Failover adds operational work")],
        "assumptions": ["A small team operates the system", "Traffic is spread evenly over the day"],
        "risks": ["Database becomes a bottleneck at very high load"],
    },
    "microservices": {
        "name": "Microservices with API gateway",
        "summary": "Independent services per domain area, each owning its data, exposed through an API gateway.",
        "components": [("API gateway", "Routing, authentication and rate limiting", "Kong / Spring Cloud Gateway"),
                       ("Domain services", "Independently deployable services per business capability", "Spring Boot"),
                       ("Per-service databases", "Each service owns its data", "PostgreSQL"),
                       ("Container platform", "Deploys and scales services", "Kubernetes")],
        "decisions": [("deployment", "Containerised services on Kubernetes", "Independent deployment and scaling", "High operational complexity"),
                      ("data_management", "Database per service", "Clear data ownership", "Cross-service consistency is harder"),
                      ("communication", "Synchronous REST between services", "Simple request/response model", "Cascading failures without timeouts"),
                      ("scaling", "Autoscale each service on its own metrics", "Scales hot paths independently", "Needs good monitoring"),
                      ("security", "Gateway-level authentication, service-to-service tokens", "Consistent perimeter control", "More surfaces to secure"),
                      ("resilience", "Replicated services with health checks and circuit breakers", "Single-instance failure is tolerated", "More infrastructure to maintain")],
        "assumptions": ["The team has container and Kubernetes experience", "A cloud platform is available"],
        "risks": ["Operational overhead may exceed a small team's capacity", "Distributed transactions are error-prone"],
    },
    "event_driven": {
        "name": "Event-driven architecture with message broker",
        "summary": "Services communicate through events on a message broker; slow or failure-prone work is processed asynchronously.",
        "components": [("API service", "Accepts requests and publishes events", "Spring Boot"),
                       ("Message broker", "Durable event log and queues", "Kafka / RabbitMQ"),
                       ("Worker services", "Consume events and perform processing", "Spring Boot"),
                       ("Datastore", "Persists state and event results", "PostgreSQL")],
        "decisions": [("communication", "Asynchronous messaging through a broker", "Decouples producers from consumers", "Eventual consistency and harder debugging"),
                      ("resilience", "Durable queues with retries and dead-letter handling", "Accepted work is not lost", "Duplicate processing must be handled"),
                      ("scaling", "Scale workers independently of the API", "Absorbs bursts of load", "Backlog monitoring needed"),
                      ("data_management", "Idempotent consumers writing to the datastore", "Safe retries", "Extra design effort per consumer"),
                      ("deployment", "Containerised API and workers", "Independent scaling units", "More infrastructure than a monolith"),
                      ("security", "Authenticated producers and encrypted broker traffic", "Protects message integrity", "Key management overhead")],
        "assumptions": ["Eventual consistency is acceptable for non-critical flows", "Operating a broker is feasible"],
        "risks": ["Message ordering and duplicates complicate correctness"],
    },
}
_REJECTED = {
    "modular_monolith": [("Distributed services", "More operational overhead than the stated load justifies")],
    "microservices": [("Single deployable application", "Cannot scale or fail over its parts independently")],
    "event_driven": [("Synchronous request/response only", "Does not absorb bursts or retries safely")],
}


def _load_level(text: str) -> int:
    """Largest 'N concurrent users' figure mentioned in the requirements."""
    nums = [int(m.replace(",", "")) for m in re.findall(r"(\d[\d,]*)\s+concurrent", text)]
    return max(nums) if nums else 0


def _pick_style(req: dict) -> str:
    text = " ".join(req["functional_requirements"] + req["non_functional_requirements"]).lower()
    if "burst" in text or "silently lost" in text:
        return "event_driven"
    return "microservices" if _load_level(text) >= 5000 else "modular_monolith"


def demo_architecture(req: dict) -> dict:
    """Canned architecture whose style follows the load in the requirements (so the
    requirement-change comparison shows something). NOT produced by an LLM."""
    all_ids = [f"F{i}" for i in range(1, len(req["functional_requirements"]) + 1)] + \
              [f"Q{i}" for i in range(1, len(req["non_functional_requirements"]) + 1)]
    style = _pick_style(req)
    t = _STYLE_TEMPLATES[style]
    skip_group = 5 if style == "microservices" else None  # leave a gap to show coverage
    decisions = []
    for j, (cat, choice, why, trade) in enumerate(t["decisions"]):
        refs = [] if j == skip_group else [r for i, r in enumerate(all_ids) if i % 6 == j]
        decisions.append({"category": cat, "choice": choice, "rationale": why,
                          "requirements_addressed": refs, "trade_offs": trade})
    return {"name": t["name"], "style": style, "summary": t["summary"],
            "components": [{"name": a, "responsibility": b, "technology": c}
                           for a, b, c in t["components"]],
            "decisions": decisions, "assumptions": t["assumptions"],
            "main_risks": t["risks"],
            "rejected_options": [{"option": o, "reason": r} for o, r in _REJECTED[style]]}


def demo_baseline_text() -> str:
    return ("I would build this as a modular monolith with a PostgreSQL database and a "
            "Redis cache behind a load balancer. It is simple to maintain and can be "
            "scaled by adding application instances.")


def demo_judge(req: dict, architecture_text: str) -> dict:
    m = re.search(r"^Style:\s*(\w+)", architecture_text, re.M)
    style = m.group(1) if m and m.group(1) in ("modular_monolith", "microservices", "event_driven") else "modular_monolith"
    load = _load_level(" ".join(req["non_functional_requirements"]))
    base = {"modular_monolith": dict(maintainability=5, scalability=3, performance=3, security=4, reliability=3),
            "microservices": dict(maintainability=3, scalability=5, performance=4, security=4, reliability=4),
            "event_driven": dict(maintainability=3, scalability=5, performance=4, security=3, reliability=4)}[style]
    if style == "modular_monolith":
        if load >= 5000:
            base.update(scalability=2, performance=2, reliability=2)
        elif 0 < load <= 200:
            base.update(scalability=4, performance=4, reliability=4)
    if style == "microservices" and 0 < load <= 200:
        base.update(maintainability=2)  # over-engineered for a small system
    scores = [{"attribute": a, "score": s,
               "scenario": f"DEMO scenario for {a}: a stimulus derived from the requirements and the expected response.",
               "justification": "DEMO MODE: canned justification, not produced by an LLM."}
              for a, s in base.items()]
    return {"scores": scores, "summary": "DEMO MODE: synthetic evaluation."}
