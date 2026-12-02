from __future__ import annotations

import asyncio
import csv
import html
import io
import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from xml.etree import ElementTree

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DB_PATH = Path(os.getenv("RESEARCH_DB_PATH", str(ROOT / "data" / "research.db")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_crossref_cache: dict[str, tuple[datetime, list[dict]]] = {}
_crossref_lock = asyncio.Lock()

def connect():
    db = sqlite3.connect(DB_PATH, timeout=20, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    return db

@contextmanager
def db_session():
    db = connect()
    try:
        yield db
    except Exception:
        if db.in_transaction:
            db.rollback()
        raise
    finally:
        db.close()

def now():
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def init_db():
    with db_session() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS researchers(id INTEGER PRIMARY KEY, full_name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, affiliation TEXT NOT NULL DEFAULT '', research_area TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS journals(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, issn TEXT NOT NULL DEFAULT '', publisher TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS conferences(id INTEGER PRIMARY KEY, name TEXT NOT NULL, acronym TEXT NOT NULL DEFAULT '', research_area TEXT NOT NULL DEFAULT '', location TEXT NOT NULL DEFAULT '', start_date TEXT NOT NULL DEFAULT '', end_date TEXT NOT NULL DEFAULT '', deadline TEXT NOT NULL DEFAULT '', website TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS publications(id INTEGER PRIMARY KEY, title TEXT NOT NULL, doi TEXT UNIQUE, year INTEGER NOT NULL, research_area TEXT NOT NULL DEFAULT 'General', venue TEXT NOT NULL DEFAULT '', journal_id INTEGER REFERENCES journals(id), abstract TEXT NOT NULL DEFAULT '', source_url TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS publication_authors(publication_id INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE, researcher_id INTEGER NOT NULL REFERENCES researchers(id), author_order INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(publication_id,researcher_id));
        CREATE TABLE IF NOT EXISTS submissions(id INTEGER PRIMARY KEY, publication_id INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE, conference_id INTEGER NOT NULL REFERENCES conferences(id), status TEXT NOT NULL DEFAULT 'Draft', submitted_at TEXT, review_due TEXT NOT NULL DEFAULT '', decision_note TEXT NOT NULL DEFAULT '', UNIQUE(publication_id,conference_id));
        CREATE INDEX IF NOT EXISTS pub_year_idx ON publications(year);
        CREATE INDEX IF NOT EXISTS submission_status_idx ON submissions(status);
        """)
        if db.execute("SELECT COUNT(*) FROM researchers").fetchone()[0]:
            return
        researchers=[("Asha Rao","asha.rao@example.test","Centre for AI Research","Machine Learning"),("Milan Shah","milan.shah@example.test","Institute for Data Science","Natural Language Processing"),("Leena Iyer","leena.iyer@example.test","Centre for AI Research","Responsible AI"),("Omar Khan","omar.khan@example.test","Open Systems Lab","Computer Vision"),("Nora Das","nora.das@example.test","Institute for Data Science","Machine Learning")]
        ids=[]
        for name,email,aff,area in researchers:
            ids.append(db.execute("INSERT INTO researchers(full_name,email,affiliation,research_area,created_at) VALUES(?,?,?,?,?)",(name,email,aff,area,now())).lastrowid)
        confs=[("International Conference on Learning Representations","ICLR","Machine Learning","Singapore","2027-04-24","2027-04-28","2026-09-25","https://iclr.cc"),("Conference on Empirical Methods in Natural Language Processing","EMNLP","Natural Language Processing","Budapest","2027-11-07","2027-11-11","2027-06-05","https://aclweb.org"),("ACM Conference on Fairness, Accountability, and Transparency","FAccT","Responsible AI","Amsterdam","2027-06-01","2027-06-04","2027-01-12","https://facctconference.org"),("Computer Vision and Pattern Recognition","CVPR","Computer Vision","Denver","2027-06-19","2027-06-25","2027-01-15","https://cvpr.thecvf.com")]
        conf_ids=[]
        for c in confs:
            conf_ids.append(db.execute("INSERT INTO conferences(name,acronym,research_area,location,start_date,end_date,deadline,website) VALUES(?,?,?,?,?,?,?,?)",c).lastrowid)
        journals=[("Journal of Machine Learning Research","1532-4435","Microtome Publishing"),("Nature Machine Intelligence","2522-5839","Springer Nature"),("Transactions of the ACL","2307-387X","Association for Computational Linguistics")]
        journal_ids=[db.execute("INSERT INTO journals(name,issn,publisher) VALUES(?,?,?)",j).lastrowid for j in journals]
        pubs=[("Reliable Learning under Distribution Shift",2025,"Machine Learning","Journal of Machine Learning Research",journal_ids[0],"A study of robust evaluation and adaptation under changing data distributions.","10.5555/rel.2025.041",[ids[0],ids[4]]),("Measuring Calibration in Language Models",2024,"Natural Language Processing","Transactions of the ACL",journal_ids[2],"We study confidence estimation and calibration in large language models.","10.5555/cal.2024.018",[ids[1],ids[0]]),("A Practical Framework for Auditing Vision Systems",2025,"Responsible AI","Nature Machine Intelligence",journal_ids[1],"A reproducible audit framework for deployed computer vision systems.","10.5555/audit.2025.109",[ids[2],ids[3]]),("Sparse Attention for Long-Context Reasoning",2023,"Natural Language Processing","Transactions of the ACL",journal_ids[2],"An efficient attention mechanism for long-document reasoning.","10.5555/sparse.2023.022",[ids[1],ids[4]]),("Self-Supervised Visual Representation Learning",2022,"Computer Vision","Nature Machine Intelligence",journal_ids[1],"An empirical comparison of self-supervised visual learning objectives.","10.5555/visual.2022.073",[ids[3],ids[0]]),("Open Benchmarks for Responsible AI",2026,"Responsible AI","Journal of Machine Learning Research",journal_ids[0],"A shared benchmark suite for evaluating responsible AI methods.","10.5555/bench.2026.005",[ids[2],ids[4]])]
        pub_ids=[]
        for title,year,area,venue,jid,abstract,doi,authors in pubs:
            pid=db.execute("INSERT INTO publications(title,doi,year,research_area,venue,journal_id,abstract,source_url,created_at) VALUES(?,?,?,?,?,?,?,?,?)",(title,doi,year,area,venue,jid,abstract,"https://doi.org/"+doi,now())).lastrowid
            pub_ids.append(pid)
            for order,rid in enumerate(authors): db.execute("INSERT INTO publication_authors VALUES(?,?,?)",(pid,rid,order))
        for p,c,status,submitted,due,note in [(0,0,"Under Review","2026-12-01","2027-01-15","Awaiting reviewer assignment"),(1,1,"Revision Requested","2026-11-22","2026-12-20","Clarify evaluation protocol"),(2,2,"Accepted","2026-11-10","2027-01-10","Camera-ready due soon"),(3,1,"Draft",None,"2027-06-05","Submission in preparation"),(4,3,"Rejected","2026-10-18","","Consider alternate venue"),(5,0,"Submitted","2026-11-29","2027-02-01","Awaiting initial screening")]:
            db.execute("INSERT INTO submissions(publication_id,conference_id,status,submitted_at,review_due,decision_note) VALUES(?,?,?,?,?,?)",(pub_ids[p],conf_ids[c],status,submitted,due,note))

class ResearcherIn(BaseModel):
    full_name: str = Field(min_length=2,max_length=100)
    email: str = Field(min_length=6,max_length=140)
    affiliation: str = Field(default="",max_length=160)
    research_area: str = Field(default="",max_length=100)
    @field_validator("email")
    @classmethod
    def valid_email(cls,v):
        v=v.strip().lower()
        if not EMAIL_RE.fullmatch(v): raise ValueError("Enter a valid email")
        return v

class PublicationIn(BaseModel):
    title: str = Field(min_length=4,max_length=300)
    authors: list[str] = Field(min_length=1,max_length=20)
    doi: str | None = None
    year: int = Field(ge=1900,le=2100)
    research_area: str = Field(default="General",max_length=100)
    venue: str = Field(default="",max_length=180)
    abstract: str = Field(default="",max_length=5000)
    source_url: str = Field(default="",max_length=500)

class ConferenceIn(BaseModel):
    name: str = Field(min_length=3,max_length=220)
    acronym: str = Field(default="",max_length=30)
    research_area: str = Field(default="General",max_length=100)
    location: str = Field(default="",max_length=120)
    start_date: str = ""
    end_date: str = ""
    deadline: str = ""
    website: str = ""

class SubmissionIn(BaseModel):
    publication_id: int
    conference_id: int
    status: Literal["Draft","Submitted","Under Review","Revision Requested","Accepted","Rejected","Withdrawn"] = "Draft"
    review_due: str = ""
    decision_note: str = ""

class SourceImportIn(BaseModel):
    url: str = Field(min_length=12, max_length=1000)

ALLOWED_SOURCE_HOSTS = {
    "api.crossref.org", "api.openalex.org", "arxiv.org", "export.arxiv.org",
    "aclanthology.org", "www.aclanthology.org", "proceedings.mlr.press",
    "dblp.org", "www.dblp.org",
}

class ScholarlyPageParser(HTMLParser):
    """Read citation tags and JSON-LD from allowlisted scholarly pages."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, list[str]] = {}
        self.title_parts: list[str] = []
        self.in_title = False
        self.jsonld_parts: list[str] = []
        self.in_jsonld = False
        self.jsonld: list[object] = []
        self.canonical = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta":
            key = (attrs.get("name") or attrs.get("property") or attrs.get("itemprop") or "").lower()
            value = (attrs.get("content") or "").strip()
            if key and value:
                self.meta.setdefault(key, []).append(value)
        elif tag == "link" and "canonical" in (attrs.get("rel") or "").lower():
            self.canonical = attrs.get("href", "")
        elif tag == "title":
            self.in_title = True
        elif tag == "script" and "ld+json" in (attrs.get("type") or "").lower():
            self.in_jsonld = True
            self.jsonld_parts = []

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag == "script" and self.in_jsonld:
            raw = "".join(self.jsonld_parts).strip()
            if raw:
                try:
                    self.jsonld.append(json.loads(raw))
                except (ValueError, TypeError):
                    pass
            self.in_jsonld = False

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.in_jsonld:
            self.jsonld_parts.append(data)

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield

app=FastAPI(title="Research Atlas",version="1.0.0",lifespan=lifespan)
app.mount("/static",StaticFiles(directory=STATIC),name="static")

@app.get("/",response_class=HTMLResponse)
def home(): return HTMLResponse((STATIC/"index.html").read_text(encoding="utf-8"))

@app.get("/api/health")
def health():
    with db_session() as db: db.execute("SELECT 1")
    return {"status":"ok"}

@app.get("/api/dashboard")
def dashboard():
    with db_session() as db:
        return {"researchers":db.execute("SELECT COUNT(*) FROM researchers").fetchone()[0],"publications":db.execute("SELECT COUNT(*) FROM publications").fetchone()[0],"conferences":db.execute("SELECT COUNT(*) FROM conferences").fetchone()[0],"active_submissions":db.execute("SELECT COUNT(*) FROM submissions WHERE status IN ('Submitted','Under Review','Revision Requested')").fetchone()[0],"accepted":db.execute("SELECT COUNT(*) FROM submissions WHERE status='Accepted'").fetchone()[0],"recent":[dict(r) for r in db.execute("SELECT p.id,p.title,p.year,p.research_area,p.doi,s.status,c.acronym AS conference FROM publications p LEFT JOIN submissions s ON s.publication_id=p.id LEFT JOIN conferences c ON c.id=s.conference_id ORDER BY p.year DESC,p.id DESC LIMIT 6")]}

@app.get("/api/researchers")
def researchers(search:str=Query(default="",max_length=100)):
    with db_session() as db:
        rows=db.execute("SELECT r.*,COUNT(pa.publication_id) AS publication_count FROM researchers r LEFT JOIN publication_authors pa ON pa.researcher_id=r.id WHERE r.full_name LIKE ? OR r.email LIKE ? OR r.affiliation LIKE ? GROUP BY r.id ORDER BY r.full_name",(f"%{search}%",)*3).fetchall()
    return {"items":[dict(r) for r in rows]}

@app.post("/api/researchers",status_code=201)
def add_researcher(body:ResearcherIn):
    try:
        with db_session() as db: cur=db.execute("INSERT INTO researchers(full_name,email,affiliation,research_area,created_at) VALUES(?,?,?,?,?)",(body.full_name.strip(),body.email,body.affiliation,body.research_area,now()))
    except sqlite3.IntegrityError as e: raise HTTPException(409,"That researcher email already exists") from e
    return {"id":cur.lastrowid,"status":"created"}

def publication_query(db,where="",params=()):
    return db.execute(f"""SELECT p.*,j.name AS journal,GROUP_CONCAT(r.full_name,'; ') AS authors,COUNT(s.id) AS submission_count
        FROM publications p LEFT JOIN journals j ON j.id=p.journal_id
        LEFT JOIN publication_authors pa ON pa.publication_id=p.id LEFT JOIN researchers r ON r.id=pa.researcher_id
        LEFT JOIN submissions s ON s.publication_id=p.id {where} GROUP BY p.id ORDER BY p.year DESC,p.title""",params).fetchall()

@app.get("/api/publications")
def publications(search:str=Query(default="",max_length=150),area:str=""):
    filters=[];params=[]
    if search: filters.append("(p.title LIKE ? OR p.doi LIKE ? OR r.full_name LIKE ? OR p.venue LIKE ?)");params += [f"%{search}%"]*4
    if area: filters.append("p.research_area=?");params.append(area)
    where="WHERE "+" AND ".join(filters) if filters else ""
    with db_session() as db: rows=publication_query(db,where,params)
    return {"items":[dict(r) for r in rows]}

def normalize_doi(value):
    if not value:return None
    match=DOI_RE.search(value.strip())
    return match.group(0).rstrip(".,;)").lower() if match else None

@app.post("/api/publications",status_code=201)
def add_publication(body:PublicationIn):
    doi=normalize_doi(body.doi)
    with db_session() as db:
        if doi and db.execute("SELECT 1 FROM publications WHERE lower(doi)=?",(doi,)).fetchone():raise HTTPException(409,"Duplicate DOI: this publication is already in the catalogue")
        existing=db.execute("SELECT 1 FROM publications WHERE lower(title)=lower(?) AND year=?",(body.title.strip(),body.year)).fetchone()
        if existing:raise HTTPException(409,"Possible duplicate: a publication with this title and year already exists")
        try:
            db.execute("BEGIN IMMEDIATE")
            pid=db.execute("INSERT INTO publications(title,doi,year,research_area,venue,abstract,source_url,created_at) VALUES(?,?,?,?,?,?,?,?)",(body.title.strip(),doi,body.year,body.research_area,body.venue,body.abstract,body.source_url,now())).lastrowid
            for order,name in enumerate(body.authors):
                name=name.strip()
                if not name:continue
                row=db.execute("SELECT id FROM researchers WHERE lower(full_name)=lower(?)",(name,)).fetchone()
                rid=row["id"] if row else db.execute("INSERT INTO researchers(full_name,email,affiliation,research_area,created_at) VALUES(?,?,?,?,?)",(name,f"unlisted-{pid}-{order}@example.test","External author",body.research_area,now())).lastrowid
                db.execute("INSERT OR IGNORE INTO publication_authors VALUES(?,?,?)",(pid,rid,order))
            db.commit()
        except sqlite3.IntegrityError as e:
            db.rollback();raise HTTPException(409,"Duplicate publication record") from e
    return {"id":pid,"doi":doi,"status":"created"}

@app.get("/api/conferences")
def conferences(search:str=""):
    with db_session() as db:
        rows=db.execute("SELECT c.*,COUNT(s.id) AS submission_count FROM conferences c LEFT JOIN submissions s ON s.conference_id=c.id WHERE c.name LIKE ? OR c.acronym LIKE ? OR c.research_area LIKE ? GROUP BY c.id ORDER BY c.start_date",(f"%{search}%",)*3).fetchall()
    return {"items":[dict(r) for r in rows]}

@app.post("/api/conferences",status_code=201)
def add_conference(body:ConferenceIn):
    with db_session() as db: cur=db.execute("INSERT INTO conferences(name,acronym,research_area,location,start_date,end_date,deadline,website) VALUES(?,?,?,?,?,?,?,?)",tuple(body.model_dump().values()))
    return {"id":cur.lastrowid,"status":"created"}

@app.get("/api/submissions")
def submissions(status:str="all"):
    with db_session() as db:
        q="SELECT s.*,p.title,p.doi,p.year,c.name AS conference,c.acronym,GROUP_CONCAT(r.full_name,'; ') AS authors FROM submissions s JOIN publications p ON p.id=s.publication_id JOIN conferences c ON c.id=s.conference_id LEFT JOIN publication_authors pa ON pa.publication_id=p.id LEFT JOIN researchers r ON r.id=pa.researcher_id"
        params=()
        if status!="all":q+=" WHERE s.status=?";params=(status,)
        rows=db.execute(q+" GROUP BY s.id ORDER BY COALESCE(s.review_due,'9999-12-31')",params).fetchall()
    return {"items":[dict(r) for r in rows]}

@app.post("/api/submissions",status_code=201)
def add_submission(body:SubmissionIn):
    try:
        with db_session() as db: cur=db.execute("INSERT INTO submissions(publication_id,conference_id,status,submitted_at,review_due,decision_note) VALUES(?,?,?,?,?,?)",(body.publication_id,body.conference_id,body.status,now() if body.status!="Draft" else None,body.review_due,body.decision_note))
    except sqlite3.IntegrityError as e:raise HTTPException(409,"Submission already exists for this publication and conference") from e
    return {"id":cur.lastrowid,"status":body.status}

@app.patch("/api/submissions/{sid}")
def update_submission(sid:int,status:Literal["Draft","Submitted","Under Review","Revision Requested","Accepted","Rejected","Withdrawn"],decision_note:str=""):
    with db_session() as db:
        cur=db.execute("UPDATE submissions SET status=?,decision_note=?,submitted_at=CASE WHEN ?='Submitted' AND submitted_at IS NULL THEN ? ELSE submitted_at END WHERE id=?",(status,decision_note,status,now(),sid))
        if not cur.rowcount:raise HTTPException(404,"Submission not found")
    return {"id":sid,"status":status}

@app.get("/api/import/crossref")
async def crossref(query:str=Query(min_length=3,max_length=120)):
    key=query.strip().lower()
    async with _crossref_lock:
        if key in _crossref_cache and datetime.now(UTC)-_crossref_cache[key][0]<timedelta(minutes=15):return {"source":"Crossref","items":_crossref_cache[key][1]}
        try:
            async with httpx.AsyncClient(timeout=15,headers={"User-Agent":"ResearchAtlas/1.0 (academic demo)"}) as client:
                response=await client.get("https://api.crossref.org/works",params={"query.bibliographic":query,"rows":8,"select":"DOI,title,author,published,container-title,URL,abstract"})
                response.raise_for_status(); message=response.json()["message"]["items"]
        except (httpx.HTTPError,ValueError,KeyError) as e:raise HTTPException(502,"Crossref is temporarily unavailable") from e
        items=[]
        for item in message:
            titles=item.get("title") or [""]; authors=item.get("author") or []
            year=((item.get("published") or {}).get("date-parts") or [[None]])[0][0]
            items.append({"title":titles[0],"doi":normalize_doi(item.get("DOI")),"authors":[f"{a.get('given','')} {a.get('family','')}".strip() for a in authors],"year":year,"venue":(item.get("container-title") or [""])[0],"source_url":item.get("URL","")})
        _crossref_cache[key]=(datetime.now(UTC),items)
        return {"source":"Crossref","items":items}

@app.post("/api/import/crossref")
def import_crossref(body:PublicationIn): return add_publication(body)

def _pick_meta(parser: ScholarlyPageParser, *keys: str) -> str:
    for key in keys:
        values = parser.meta.get(key.lower()) or []
        if values and values[0].strip():
            return values[0].strip()
    return ""

def _walk_jsonld(value):
    if isinstance(value, dict):
        yield value
        graph = value.get("@graph")
        if isinstance(graph, list):
            for child in graph:
                yield from _walk_jsonld(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_jsonld(child)

def _date_year(value):
    if isinstance(value, int) and 1900 <= value <= 2100:
        return value
    match = YEAR_RE.search(str(value or ""))
    return int(match.group(0)) if match else None

def _record_from_crossref(item, source_url):
    title = (item.get("title") or [""])[0]
    authors = [" ".join(part for part in (a.get("given", ""), a.get("family", "")) if part).strip()
               for a in item.get("author", [])]
    authors = [a for a in authors if a]
    year = (((item.get("published") or item.get("issued") or {}).get("date-parts") or [[None]])[0][0])
    event = item.get("event") or {}
    if isinstance(event, str):
        event = {"name": event}
    if not isinstance(event, dict):
        event = {}
    conference_name = (event.get("name") or item.get("event-name") or "")
    return {
        "title": title, "authors": authors, "year": _date_year(year),
        "doi": normalize_doi(item.get("DOI")),
        "venue": (item.get("container-title") or item.get("publisher") or [""])[0] if isinstance(item.get("container-title") or item.get("publisher") or [""], list) else (item.get("publisher") or ""),
        "abstract": re.sub(r"<[^>]+>", " ", html.unescape(item.get("abstract", ""))).strip(),
        "source_url": source_url,
        "conference": {"name": conference_name, "acronym": event.get("acronym", ""),
            "location": event.get("location") or item.get("event-place") or "",
            "start_date": str(event.get("start" ) or item.get("event-start") or "")[:10],
            "end_date": str(event.get("end") or item.get("event-end") or "")[:10],
            "deadline": "", "website": ""},
    }

def _record_from_openalex(item, source_url):
    primary = item.get("primary_location") or {}
    source = primary.get("source") or {}
    authors = [((a.get("author") or {}).get("display_name", "")).strip() for a in item.get("authorships", [])]
    return {"title": item.get("title") or "", "authors": [a for a in authors if a],
        "year": _date_year(item.get("publication_year")), "doi": normalize_doi(item.get("doi")),
        "venue": source.get("display_name") or "", "abstract": "",
        "source_url": source_url,
        "conference": {"name": "", "acronym": "", "location": "", "start_date": "", "end_date": "", "deadline": "", "website": ""}}

def _record_from_html(text, source_url):
    parser = ScholarlyPageParser()
    parser.feed(text[:2_000_000])
    title = _pick_meta(parser, "citation_title", "dc.title", "dcterms.title", "og:title", "title")
    if not title:
        title = " ".join(" ".join(parser.title_parts).split())
    authors = []
    for key in ("citation_author", "dc.creator", "dcterms.creator", "author"):
        authors.extend(parser.meta.get(key, []))
    venue = _pick_meta(parser, "citation_journal_title", "citation_conference_title", "citation_conference", "publication_venue", "prism.publicationname")
    year = _date_year(_pick_meta(parser, "citation_publication_date", "citation_date", "dc.date", "dcterms.issued", "date"))
    doi = normalize_doi(_pick_meta(parser, "citation_doi", "dc.identifier", "prism.doi", "doi"))
    abstract = _pick_meta(parser, "citation_abstract", "dc.description", "description", "og:description")
    conference_name = _pick_meta(parser, "citation_conference_title", "citation_conference", "conference_name", "event.name")
    conference = {"name": conference_name, "acronym": _pick_meta(parser, "citation_conference_abbrev", "conference_acronym"),
        "location": _pick_meta(parser, "citation_conference_location", "conference_location", "event.location"),
        "start_date": _pick_meta(parser, "citation_conference_start_date", "conference_start_date", "event.startdate")[:10],
        "end_date": _pick_meta(parser, "citation_conference_end_date", "conference_end_date", "event.enddate")[:10],
        "deadline": _pick_meta(parser, "citation_conference_submission_deadline", "conference_deadline"), "website": ""}
    for node in (node for document in parser.jsonld for node in _walk_jsonld(document)):
        types = node.get("@type", [])
        if isinstance(types, str):
            types = [types]
        if any(t.lower() in {"event", "conferenceevent"} for t in types):
            conference["name"] = conference["name"] or node.get("name", "")
            conference["start_date"] = conference["start_date"] or str(node.get("startDate", ""))[:10]
            conference["end_date"] = conference["end_date"] or str(node.get("endDate", ""))[:10]
            location = node.get("location") or {}
            if isinstance(location, dict):
                conference["location"] = conference["location"] or location.get("name", "")
        if not title:
            title = node.get("headline") or node.get("name") or title
        if not abstract:
            abstract = node.get("description") or abstract
        if not authors and node.get("author"):
            raw_authors = node["author"] if isinstance(node["author"], list) else [node["author"]]
            authors.extend(a.get("name", "") if isinstance(a, dict) else str(a) for a in raw_authors)
        year = year or _date_year(node.get("datePublished"))
        doi = doi or normalize_doi(node.get("identifier"))
    source = source_url
    if not doi:
        match = DOI_RE.search(text[:2_000_000])
        doi = normalize_doi(match.group(0)) if match else None
    return {"title": title, "authors": list(dict.fromkeys(a.strip() for a in authors if a.strip())),
        "year": year, "doi": doi, "venue": venue or conference_name, "abstract": abstract,
        "source_url": source, "conference": conference}

@app.post("/api/extract/source")
async def extract_source(body: SourceImportIn):
    parsed = urlparse(body.url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https" or host not in ALLOWED_SOURCE_HOSTS or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise HTTPException(400, "Use an HTTPS page from Crossref, OpenAlex, arXiv, ACL Anthology, PMLR, or DBLP.")
    target = body.url.strip()
    try:
        async with httpx.AsyncClient(timeout=18, follow_redirects=False, trust_env=False,
                headers={"User-Agent": "ResearchAtlas/1.0 (academic metadata import)", "Accept": "application/json, application/atom+xml, text/html, application/xml;q=0.9, */*;q=0.5"}) as client:
            async with client.stream("GET", target) as response:
                if response.is_redirect:
                    raise HTTPException(400, "This source redirected. Paste its final HTTPS academic page URL.")
                response.raise_for_status()
                if int(response.headers.get("content-length", "0") or 0) > 2_000_000:
                    raise HTTPException(413, "Academic source pages must be under 2 MB.")
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > 2_000_000:
                        raise HTTPException(413, "Academic source pages must be under 2 MB.")
                    chunks.append(chunk)
                content = b"".join(chunks)
                content_type = response.headers.get("content-type", "").lower()
                encoding = response.encoding or "utf-8"
    except HTTPException:
        raise
    except (httpx.HTTPError, UnicodeError, ValueError) as e:
        raise HTTPException(502, "The academic source could not be fetched. Check the URL or try again.") from e
    text = content.decode(encoding, errors="replace")
    try:
        if "json" in content_type or host in {"api.crossref.org", "api.openalex.org"}:
            payload = json.loads(text)
            if host == "api.crossref.org":
                message = payload.get("message", {})
                item = (message.get("items") or [{}])[0] if isinstance(message.get("items"), list) else message
                record = _record_from_crossref(item, target)
            else:
                item = payload.get("results", [{}])[0] if isinstance(payload.get("results"), list) else payload
                record = _record_from_openalex(item, target)
        elif "xml" in content_type or host in {"arxiv.org", "export.arxiv.org"}:
            root = ElementTree.fromstring(text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            entry = root.find("a:entry", ns) or root
            authors = [n.text.strip() for n in entry.findall("a:author/a:name", ns) if n.text]
            title = " ".join((entry.findtext("a:title", default="", namespaces=ns)).split())
            published = entry.findtext("a:published", default="", namespaces=ns)
            summary = " ".join((entry.findtext("a:summary", default="", namespaces=ns)).split())
            doi = normalize_doi(entry.findtext("a:doi", default="", namespaces=ns))
            if not doi:
                doi = normalize_doi(" ".join(n.text or "" for n in entry.findall("a:link", ns) if n.attrib.get("title", "").lower() == "doi"))
            journal = entry.findtext("a:journal_ref", default="", namespaces=ns)
            record = {"title": title, "authors": authors, "year": _date_year(published), "doi": doi,
                "venue": journal, "abstract": summary, "source_url": target,
                "conference": {"name": "", "acronym": "", "location": "", "start_date": "", "end_date": "", "deadline": "", "website": ""}}
        else:
            record = _record_from_html(text, target)
    except (ValueError, TypeError, KeyError, ElementTree.ParseError) as e:
        raise HTTPException(422, "The page is permitted but its academic metadata could not be parsed.") from e
    record["source"] = host
    if not record.get("title"):
        raise HTTPException(422, "No publication title was found. Try a publication landing page with citation metadata.")
    return record

@app.get("/api/extract")
def extract_patterns(text:str=Query(min_length=1,max_length=20000)):
    return {"dois":sorted(set(normalize_doi(x) for x in DOI_RE.findall(text) if normalize_doi(x))),"emails":sorted(set(EMAIL_RE.findall(text))),"years":sorted(set(map(int,YEAR_RE.findall(text))))}

@app.get("/api/reports")
def reports():
    with db_session() as db: pubs=[dict(r) for r in publication_query(db)]
    frame=pd.DataFrame(pubs)
    if frame.empty:return {"totals":{"publications":0,"researchers":0,"conferences":0},"by_year":[],"by_area":[],"by_author":[],"by_conference":[]}
    frame["year"]=pd.to_numeric(frame["year"])
    by_year=frame.groupby("year").size().reset_index(name="count").to_dict("records")
    by_area=frame.groupby("research_area").size().sort_values(ascending=False).rename("count").reset_index().to_dict("records")
    author_counts={}
    for row in pubs:
        for name in (row.get("authors") or "").split("; "):
            if name:author_counts[name]=author_counts.get(name,0)+1
    by_author=sorted([{"author":k,"count":v} for k,v in author_counts.items()],key=lambda x:(-x["count"],x["author"]))
    with db_session() as db: by_conference=[dict(r) for r in db.execute("SELECT c.acronym AS conference,COUNT(s.id) AS submissions,SUM(s.status='Accepted') AS accepted FROM conferences c LEFT JOIN submissions s ON s.conference_id=c.id GROUP BY c.id ORDER BY submissions DESC")]
    return {"totals":{"publications":len(frame),"researchers":int(sum(author_counts.values()) and frame["authors"].nunique()),"conferences":len(by_conference),"mean_year":float(np.mean(frame["year"].to_numpy()))},"by_year":by_year,"by_area":by_area,"by_author":by_author[:12],"by_conference":by_conference}

@app.get("/api/reports/author/{researcher_id}")
def author_report(researcher_id:int):
    with db_session() as db:
        author=db.execute("SELECT * FROM researchers WHERE id=?",(researcher_id,)).fetchone()
        if not author:raise HTTPException(404,"Researcher not found")
        rows=db.execute("SELECT p.title,p.doi,p.year,p.research_area,p.venue FROM publications p JOIN publication_authors pa ON pa.publication_id=p.id WHERE pa.researcher_id=? ORDER BY p.year DESC",(researcher_id,)).fetchall()
    return {"researcher":dict(author),"publications":[dict(r) for r in rows],"count":len(rows)}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("main:app",host="0.0.0.0",port=int(os.getenv("PORT","8000")))

