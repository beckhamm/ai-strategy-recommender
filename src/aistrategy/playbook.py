"""What each recommended strategy means in practice: a short, concrete roadmap."""

PLAYBOOK = {
    "Foundations first": {
        "why": "AI needs reliable, digital data. Fix capture and quality first, or any model will learn the noise.",
        "first_90_days": [
            "Move remaining paper requests and results into the LIS.",
            "Standardise test codes and units (for example LOINC / UCUM) across analyzers.",
            "Start a monthly data-quality report: missing fields, duplicate patients, late results.",
        ],
        "kpi": "Share of results captured electronically with complete metadata",
    },
    "Automation & analytics": {
        "why": "The pain point can be solved with rules, dashboards and auto-verification before any ML.",
        "first_90_days": [
            "Build a turnaround-time and workload dashboard from LIS timestamps.",
            "Introduce rule-based auto-verification for low-risk normal results.",
            "Automate recurring regulatory and management reports.",
        ],
        "kpi": "Hours of manual work removed per week",
    },
    "Buy vendor AI": {
        "why": "Data and integrations are ready, but an in-house team is not; vendor modules give value fastest.",
        "first_90_days": [
            "Shortlist AI modules offered by your LIS / analyzer / middleware vendors.",
            "Run a validation study on local data before go-live, as you would for any new test system.",
            "Define who monitors model performance and how drift is reported.",
        ],
        "kpi": "Validated accuracy on local data and time saved per case",
    },
    "Partner pilot": {
        "why": "Promising data and some skills, but not enough to own a model alone: share the risk on a scoped pilot.",
        "first_90_days": [
            "Pick one use case with a measurable outcome (for example QC anomaly detection).",
            "Agree data-sharing, privacy and IP terms with a university or vendor partner.",
            "Set go / no-go criteria for scaling before the pilot starts.",
        ],
        "kpi": "Pilot outcome versus the go / no-go criteria",
    },
    "Build in-house": {
        "why": ("Strong data, a data team, budget and appetite for risk: owning models gives control and "
                "differentiation."),
        "first_90_days": [
            "Set up a governed analytics environment with de-identified LIS extracts.",
            "Ship one model to production with monitoring, versioning and a rollback plan.",
            "Create a model-review step in the quality management system.",
        ],
        "kpi": "Models in production with documented validation and monitoring",
    },
}
