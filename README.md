# Research Atlas — Academic Research Management

A responsive research operations app for managing researcher profiles, publications, authorship, journals, conferences, paper submissions, and review decisions. It combines searchable catalogue workflows with publication trend analysis and public Crossref metadata lookup.

## Features

- Researcher profiles and publication author records.
- Publication catalogue with DOI and title/year duplicate detection.
- Journal and conference records, including dates, deadlines, location, and website.
- Submission queue with review status and decision notes.
- Crossref search and import for public scholarly metadata.
- URL based metadata extraction from HTTPS pages and APIs at Crossref, OpenAlex, arXiv, ACL Anthology, PMLR, and DBLP. The importer reads titles, authors, publication year, DOI, venue, abstract, and available conference name, dates, location, and website fields. It rejects other hosts and redirects and limits fetched pages to 2 MB.
- Regex extraction for DOI identifiers, email addresses, and publication years.
- Pandas and NumPy reports for year, research area, author contribution, and conference activity.
- Responsive dashboard with animated navigation and reduced-motion support.
- Seeded synthetic examples for first launch.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. SQLite is stored in `data/research.db`; set `RESEARCH_DB_PATH` to use another path.

## Render

- Runtime: Python
- Build: `pip install -r requirements.txt`
- Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Health check: `/api/health`

The free service uses local SQLite storage and may reset records during redeploys. Use managed Postgres or persistent storage for records that must be retained.

## Scope

Educational research-management demo with synthetic sample profiles. Crossref is used for publicly available scholarly metadata. The app does not manage peer review confidentially and has no authentication; do not upload confidential submissions or reviewer information.

