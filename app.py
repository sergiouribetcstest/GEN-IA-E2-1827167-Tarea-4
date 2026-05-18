"""
╔══════════════════════════════════════════════════════════════════╗
║          JOB RECOMMENDER — RAG + FAISS + OLLAMA                 ║
║   FastAPI monolith | embeddings: all-minilm:33m | cosine sim    ║
╚══════════════════════════════════════════════════════════════════╝

Uso:
  pip install fastapi uvicorn pandas faiss-cpu numpy ollama scikit-learn
  ollama pull all-minilm:33m
  uvicorn job_recommender:app --reload --port 8000
"""

from __future__ import annotations

import json
import time
from typing import List

import faiss
import numpy as np
import ollama
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────────────
# 1. DATOS — Chunks de posiciones de trabajo
# ─────────────────────────────────────────────────────────────────

RAW_CHUNKS = [
    {
        "Title": ".NET Developer",
        "Experience Level": "Fresher",
        "Years of Experience": "0-1",
        "Skills": "C#; VB.NET basics; .NET Framework; .NET Core fundamentals; ASP.NET; MVC; HTML; CSS; JavaScript basics; SQL Server; Entity Framework basics; LINQ; Visual Studio; Git; Unit Testing basics",
        "Responsibilities": "Assist in coding and debugging applications; Learn and apply .NET Framework and Core fundamentals; Support team in building ASP.NET MVC web applications; Write basic SQL queries and work with Entity Framework; Collaborate with peers to solve issues; Participate in code reviews for learning; Follow best practices in coding; Work with version control (Git)",
        "Keywords": ".NET; C#; ASP.NET MVC; Entity Framework; SQL Server; LINQ; Visual Studio; Unit Testing",
    },
    {
        "Title": "Python Backend Developer",
        "Experience Level": "Mid-Level",
        "Years of Experience": "2-5",
        "Skills": "Python; FastAPI; Django; REST APIs; PostgreSQL; Redis; Docker; Git; pytest; SQLAlchemy; Celery; Linux basics",
        "Responsibilities": "Design and develop scalable REST APIs; Optimize database queries and schema design; Write unit and integration tests; Containerize services with Docker; Review pull requests and mentor juniors; Participate in agile ceremonies",
        "Keywords": "Python; FastAPI; Django; REST API; PostgreSQL; Redis; Docker; pytest; SQLAlchemy",
    },
    {
        "Title": "Data Scientist",
        "Experience Level": "Mid-Level",
        "Years of Experience": "2-4",
        "Skills": "Python; pandas; NumPy; scikit-learn; TensorFlow; Matplotlib; Seaborn; SQL; Jupyter; Statistics; Machine Learning; Feature Engineering; Git",
        "Responsibilities": "Explore and clean datasets; Build and evaluate ML models; Create data visualizations; Communicate insights to stakeholders; Collaborate with engineering to deploy models; Write reproducible Jupyter notebooks",
        "Keywords": "Machine Learning; scikit-learn; TensorFlow; pandas; NumPy; Data Analysis; Jupyter; Statistics",
    },
    {
        "Title": "Frontend Developer",
        "Experience Level": "Mid-Level",
        "Years of Experience": "2-4",
        "Skills": "React; TypeScript; JavaScript; HTML5; CSS3; Tailwind CSS; Redux; Jest; Webpack; REST APIs; Git; Figma; Accessibility (WCAG)",
        "Responsibilities": "Build responsive user interfaces in React; Manage application state with Redux; Write unit tests with Jest; Collaborate with designers using Figma; Optimize performance and bundle size; Ensure WCAG accessibility compliance",
        "Keywords": "React; TypeScript; JavaScript; CSS3; Tailwind; Redux; Jest; Webpack; Figma; Accessibility",
    },
    {
        "Title": "DevOps Engineer",
        "Experience Level": "Senior",
        "Years of Experience": "5+",
        "Skills": "Kubernetes; Docker; Terraform; AWS; CI/CD; Jenkins; GitHub Actions; Prometheus; Grafana; Linux; Bash; Python scripting; Ansible",
        "Responsibilities": "Design and maintain CI/CD pipelines; Manage cloud infrastructure with Terraform; Orchestrate containers with Kubernetes; Monitor systems using Prometheus and Grafana; Automate operational tasks with Bash and Python; Ensure security and compliance best practices",
        "Keywords": "Kubernetes; Docker; Terraform; AWS; CI/CD; Jenkins; GitHub Actions; Prometheus; Grafana; Linux",
    },
    {
        "Title": "Machine Learning Engineer",
        "Experience Level": "Senior",
        "Years of Experience": "4-7",
        "Skills": "Python; PyTorch; TensorFlow; MLflow; Kubeflow; Docker; Kubernetes; SQL; Spark; Feature stores; Model serving; Git; Statistics; Deep Learning",
        "Responsibilities": "Productionize ML models at scale; Build MLOps pipelines with MLflow and Kubeflow; Develop distributed training jobs with Spark; Serve models via REST APIs; Collaborate with data scientists on model design; Monitor model drift and performance",
        "Keywords": "PyTorch; TensorFlow; MLflow; Kubeflow; MLOps; Deep Learning; Spark; Model Serving",
    },
    {
        "Title": "Cybersecurity Analyst",
        "Experience Level": "Mid-Level",
        "Years of Experience": "2-5",
        "Skills": "SIEM; IDS/IPS; Penetration Testing; Vulnerability Assessment; Python scripting; Wireshark; Metasploit; OWASP; ISO 27001; Firewalls; Incident Response; Linux",
        "Responsibilities": "Monitor security events and alerts in SIEM; Conduct vulnerability assessments and pen tests; Respond to and document security incidents; Develop security policies aligned with ISO 27001; Perform threat intelligence analysis; Collaborate with IT teams on hardening",
        "Keywords": "SIEM; Penetration Testing; Vulnerability Assessment; OWASP; ISO 27001; Incident Response; Wireshark",
    },
    {
        "Title": "Mobile Developer (iOS)",
        "Experience Level": "Mid-Level",
        "Years of Experience": "2-4",
        "Skills": "Swift; SwiftUI; UIKit; Xcode; REST APIs; CoreData; Git; Unit Testing; Combine; App Store deployment; Agile; Accessibility",
        "Responsibilities": "Develop and maintain iOS applications in Swift; Build reactive UIs with SwiftUI and UIKit; Integrate REST APIs and manage local storage with CoreData; Write unit and UI tests; Manage App Store submissions; Participate in sprint planning and retrospectives",
        "Keywords": "Swift; SwiftUI; UIKit; Xcode; CoreData; iOS; Combine; App Store; REST API",
    },
    {
        "Title": "Cloud Architect",
        "Experience Level": "Senior",
        "Years of Experience": "7+",
        "Skills": "AWS; Azure; GCP; Terraform; Kubernetes; Microservices; Serverless; Cost optimization; Security architecture; Networking; Python; Solution design",
        "Responsibilities": "Design multi-cloud architectures aligned with business goals; Lead cloud migration strategies; Define security and compliance frameworks; Optimize cloud costs and resource usage; Mentor engineering teams on cloud best practices; Evaluate and adopt emerging cloud services",
        "Keywords": "AWS; Azure; GCP; Cloud Architecture; Terraform; Kubernetes; Microservices; Serverless; Security",
    },
    {
        "Title": "Database Administrator",
        "Experience Level": "Mid-Level",
        "Years of Experience": "3-6",
        "Skills": "PostgreSQL; MySQL; SQL Server; MongoDB; Query optimization; Backup and Recovery; Replication; Performance tuning; Python scripting; Linux; Docker; ETL",
        "Responsibilities": "Administer and monitor relational and NoSQL databases; Optimize slow queries and indexing strategies; Implement backup, recovery, and replication plans; Perform database migrations; Collaborate with developers on schema design; Ensure data security and compliance",
        "Keywords": "PostgreSQL; MySQL; SQL Server; MongoDB; Query Optimization; Replication; Performance Tuning; ETL",
    },
    {
    "Title": "Frontend Developer",
    "Experience Level": "Junior",
    "Years of Experience": "0-2",
    "Skills": "HTML5; CSS3; JavaScript; React; TypeScript; Git; REST APIs; Responsive Design; Webpack; npm; Figma; Accessibility (WCAG)",
    "Responsibilities": "Build responsive and accessible UI components; Collaborate with designers to implement mockups; Consume REST APIs and manage state; Write unit tests for frontend code; Participate in code reviews; Optimize web performance and load times",
    "Keywords": "React; TypeScript; JavaScript; Responsive Design; REST APIs; Accessibility; Webpack; Git",
},
{
    "Title": "DevOps Engineer",
    "Experience Level": "Senior",
    "Years of Experience": "6+",
    "Skills": "Kubernetes; Terraform; AWS; CI/CD; Jenkins; GitHub Actions; Ansible; Docker; Linux; Bash scripting; Prometheus; Grafana; ELK Stack",
    "Responsibilities": "Design and maintain CI/CD pipelines; Manage Kubernetes clusters and containerized workloads; Provision cloud infrastructure with Terraform; Monitor system health and respond to incidents; Automate operational tasks with Bash and Ansible; Enforce security best practices across environments",
    "Keywords": "Kubernetes; Terraform; AWS; CI/CD; Docker; Prometheus; Grafana; Infrastructure as Code",
},
{
    "Title": "Machine Learning Engineer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-6",
    "Skills": "Python; TensorFlow; PyTorch; Scikit-learn; Pandas; NumPy; SQL; MLflow; Docker; REST APIs; Feature Engineering; Model Deployment",
    "Responsibilities": "Develop and train machine learning models; Build data pipelines for feature engineering; Deploy models to production via REST APIs; Monitor model performance and data drift; Collaborate with data scientists and engineers; Write reproducible ML experiments with MLflow",
    "Keywords": "Python; TensorFlow; PyTorch; MLflow; Feature Engineering; Model Deployment; Scikit-learn; Docker",
},
{
    "Title": "Cybersecurity Analyst",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-5",
    "Skills": "SIEM; Splunk; Nessus; Wireshark; IDS/IPS; Firewalls; Python; Linux; Incident Response; Vulnerability Assessment; OWASP; NIST Framework",
    "Responsibilities": "Monitor security events and alerts via SIEM; Conduct vulnerability assessments and penetration tests; Respond to and document security incidents; Analyze network traffic for anomalies; Implement firewall rules and IDS policies; Generate compliance and risk reports",
    "Keywords": "SIEM; Splunk; Incident Response; Vulnerability Assessment; Wireshark; OWASP; NIST; Penetration Testing",
},
{
    "Title": "Cloud Architect",
    "Experience Level": "Senior",
    "Years of Experience": "7+",
    "Skills": "AWS; Azure; GCP; Terraform; Kubernetes; Microservices; Networking; IAM; Cost Optimization; High Availability; Disaster Recovery; Python",
    "Responsibilities": "Design multi-cloud and hybrid cloud architectures; Define infrastructure standards and best practices; Lead cloud migration projects; Optimize cloud costs and resource utilization; Ensure high availability and disaster recovery strategies; Mentor engineering teams on cloud technologies",
    "Keywords": "AWS; Azure; GCP; Terraform; Microservices; High Availability; Disaster Recovery; Cost Optimization",
},
{
    "Title": "Data Engineer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "2-5",
    "Skills": "Python; Apache Spark; Airflow; dbt; Snowflake; BigQuery; Kafka; SQL; ETL; Data Modeling; AWS S3; Parquet",
    "Responsibilities": "Build and maintain data pipelines and ETL workflows; Design data warehouse schemas and data models; Orchestrate workflows with Apache Airflow; Integrate streaming data via Kafka; Collaborate with analysts and data scientists; Ensure data quality and pipeline reliability",
    "Keywords": "Python; Apache Spark; Airflow; dbt; Snowflake; Kafka; ETL; Data Modeling",
},
{
    "Title": "Full Stack Developer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-6",
    "Skills": "React; Node.js; Express; PostgreSQL; MongoDB; Docker; REST APIs; GraphQL; TypeScript; Redis; AWS; Git",
    "Responsibilities": "Develop end-to-end features across frontend and backend; Design and consume REST and GraphQL APIs; Optimize database queries and data access patterns; Write unit and integration tests; Deploy applications on AWS; Participate in architectural discussions and code reviews",
    "Keywords": "React; Node.js; GraphQL; PostgreSQL; Docker; REST APIs; TypeScript; AWS",
},
{
    "Title": "QA Engineer",
    "Experience Level": "Junior",
    "Years of Experience": "1-3",
    "Skills": "Selenium; Cypress; Postman; Python; Java; TestNG; JUnit; SQL; Git; Agile; Bug Tracking; Manual Testing; API Testing",
    "Responsibilities": "Design and execute manual and automated test cases; Develop automation scripts with Selenium and Cypress; Perform API testing using Postman; Track and report bugs in Jira; Participate in sprint planning and review meetings; Collaborate with developers to identify edge cases",
    "Keywords": "Selenium; Cypress; Postman; API Testing; Test Automation; Python; Java; Agile",
},
{
    "Title": "Scrum Master",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-5",
    "Skills": "Agile; Scrum; Kanban; Jira; Confluence; Stakeholder Management; Facilitation; SAFe; Risk Management; Retrospectives; Sprint Planning; Burndown Charts",
    "Responsibilities": "Facilitate daily standups, sprint planning, and retrospectives; Remove blockers for development teams; Track and communicate sprint metrics and burndown charts; Coach teams on Agile best practices; Coordinate with product owners on backlog refinement; Support continuous improvement initiatives",
    "Keywords": "Scrum; Agile; Jira; Sprint Planning; Retrospectives; Kanban; SAFe; Facilitation",
},
{
    "Title": "Mobile Developer (iOS)",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-5",
    "Skills": "Swift; Objective-C; Xcode; UIKit; SwiftUI; Core Data; REST APIs; CocoaPods; SPM; TestFlight; Firebase; Git; MVVM",
    "Responsibilities": "Develop and maintain native iOS applications; Implement MVVM architecture and design patterns; Integrate REST APIs and third-party SDKs; Write unit and UI tests for iOS apps; Manage app submissions via TestFlight and App Store Connect; Collaborate with backend and design teams",
    "Keywords": "Swift; SwiftUI; UIKit; Xcode; REST APIs; Core Data; MVVM; Firebase",
},
{
    "Title": "Backend Engineer",
    "Experience Level": "Senior",
    "Years of Experience": "5-8",
    "Skills": "Java; Spring Boot; Microservices; Kafka; PostgreSQL; Redis; Docker; Kubernetes; REST APIs; gRPC; AWS; JUnit; Maven",
    "Responsibilities": "Design and implement scalable microservices; Build event-driven systems with Kafka; Optimize database performance and caching strategies with Redis; Lead technical design discussions and code reviews; Ensure backend services meet SLA and performance targets; Mentor junior engineers",
    "Keywords": "Java; Spring Boot; Microservices; Kafka; Redis; Kubernetes; gRPC; AWS",
},
{
    "Title": "Data Scientist",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-6",
    "Skills": "Python; R; SQL; Scikit-learn; XGBoost; Jupyter; Tableau; Statistics; A/B Testing; Feature Engineering; NLP; PySpark",
    "Responsibilities": "Analyze large datasets to extract actionable insights; Build and validate predictive models; Design and evaluate A/B tests; Communicate findings to non-technical stakeholders; Collaborate with engineers to productionize models; Develop dashboards and reports with Tableau",
    "Keywords": "Python; Scikit-learn; XGBoost; A/B Testing; NLP; Statistics; Feature Engineering; Tableau",
},
{
    "Title": "Network Engineer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-6",
    "Skills": "Cisco; BGP; OSPF; VLANs; Firewalls; VPN; MPLS; Wireshark; Linux; Python; Network Monitoring; DNS; DHCP; SD-WAN",
    "Responsibilities": "Design and maintain enterprise network infrastructure; Configure and troubleshoot routers, switches, and firewalls; Implement VPN and SD-WAN solutions; Monitor network performance and resolve incidents; Automate network tasks with Python scripts; Ensure network security and compliance",
    "Keywords": "Cisco; BGP; OSPF; VPN; SD-WAN; Firewalls; Wireshark; Network Monitoring",
},
{
    "Title": "Site Reliability Engineer",
    "Experience Level": "Senior",
    "Years of Experience": "5+",
    "Skills": "Go; Python; Kubernetes; Prometheus; Grafana; PagerDuty; Terraform; AWS; Linux; SLOs/SLAs; Chaos Engineering; Incident Management",
    "Responsibilities": "Define and track SLOs and error budgets; Build and maintain observability tooling; Lead incident response and postmortems; Implement chaos engineering practices; Automate toil reduction through tooling; Collaborate with development teams to improve system reliability",
    "Keywords": "SLOs; Kubernetes; Prometheus; Grafana; Chaos Engineering; Incident Management; Terraform; Go",
},
{
    "Title": "UX/UI Designer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-5",
    "Skills": "Figma; Adobe XD; Sketch; Prototyping; User Research; Usability Testing; Design Systems; Wireframing; Accessibility; HTML; CSS; Zeplin",
    "Responsibilities": "Conduct user research and usability testing sessions; Create wireframes, prototypes, and high-fidelity mockups; Maintain and evolve the design system; Collaborate with developers to ensure design fidelity; Present design decisions to stakeholders; Advocate for accessibility best practices",
    "Keywords": "Figma; Prototyping; User Research; Usability Testing; Design Systems; Accessibility; Wireframing; Adobe XD",
},
{
    "Title": "IT Project Manager",
    "Experience Level": "Senior",
    "Years of Experience": "6+",
    "Skills": "PMP; Agile; Waterfall; Jira; MS Project; Stakeholder Management; Risk Management; Budget Planning; ITIL; Resource Allocation; Change Management; Communication",
    "Responsibilities": "Lead end-to-end IT project delivery from initiation to closure; Manage project scope, budget, timelines, and resources; Facilitate stakeholder communication and status reporting; Identify and mitigate project risks and issues; Coordinate across cross-functional teams; Drive change management and adoption",
    "Keywords": "PMP; Agile; Waterfall; Stakeholder Management; Risk Management; ITIL; Budget Planning; Change Management",
},
{
    "Title": "Embedded Systems Engineer",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-6",
    "Skills": "C; C++; RTOS; ARM Cortex; UART; SPI; I2C; CAN bus; Debugging; Oscilloscopes; Linux Kernel; Cross-compilation; Yocto; Git",
    "Responsibilities": "Develop low-level firmware for embedded microcontrollers; Implement and debug communication protocols (UART, SPI, I2C, CAN); Port and configure RTOS on ARM-based hardware; Optimize code for memory and CPU constraints; Collaborate with hardware engineers on board bring-up; Write technical documentation and test plans",
    "Keywords": "C; C++; RTOS; ARM Cortex; UART; SPI; I2C; CAN bus; Yocto; Linux Kernel; Embedded",
},
{
    "Title": "Business Intelligence Analyst",
    "Experience Level": "Mid-Level",
    "Years of Experience": "3-5",
    "Skills": "SQL; Power BI; Tableau; Python; Excel; DAX; Data Modeling; ETL; Snowflake; BigQuery; Stakeholder Communication; KPI Reporting",
    "Responsibilities": "Design and maintain BI dashboards and reports; Write complex SQL queries for data extraction and transformation; Develop data models and KPI frameworks; Collaborate with business units to understand reporting needs; Automate recurring reports with Python; Ensure data accuracy and consistency across reports",
    "Keywords": "SQL; Power BI; Tableau; DAX; Data Modeling; ETL; Snowflake; KPI Reporting",
},
{
    "Title": "Solutions Architect",
    "Experience Level": "Senior",
    "Years of Experience": "7+",
    "Skills": "AWS; Azure; Microservices; API Gateway; SOA; Enterprise Architecture; Terraform; Docker; Security Design; Integration Patterns; Python; UML; TOGAF",
    "Responsibilities": "Define technical architecture for complex enterprise solutions; Lead proof-of-concept and technology evaluation initiatives; Work closely with clients to translate business requirements into architecture; Govern architectural standards and patterns; Review and approve technical designs from delivery teams; Support pre-sales with solution design",
    "Keywords": "AWS; Azure; Microservices; Enterprise Architecture; API Gateway; TOGAF; Integration Patterns; Security Design",
},
{
    "Title": "Android Developer",
    "Experience Level": "Junior",
    "Years of Experience": "1-3",
    "Skills": "Kotlin; Java; Android SDK; Jetpack Compose; Room; Retrofit; Firebase; Git; MVVM; Coroutines; Gradle; Unit Testing",
    "Responsibilities": "Develop and maintain Android applications using Kotlin; Implement MVVM architecture with Jetpack components; Consume REST APIs using Retrofit; Persist local data with Room database; Write unit and instrumentation tests; Collaborate with backend and QA teams on feature delivery",
    "Keywords": "Kotlin; Jetpack Compose; Android SDK; MVVM; Retrofit; Room; Firebase; Coroutines",
}
]

# ─────────────────────────────────────────────────────────────────
# 2. CONVERTIR A DATAFRAME
# ─────────────────────────────────────────────────────────────────

def build_dataframe(chunks: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(chunks)
    # Texto combinado que se usará para generar embeddings
    df["text_for_embedding"] = (
        "Title: " + df["Title"] + " | "
        + "Level: " + df["Experience Level"] + " | "
        + "Years: " + df["Years of Experience"] + " | "
        + "Skills: " + df["Skills"] + " | "
        + "Responsibilities: " + df["Responsibilities"] + " | "
        + "Keywords: " + df["Keywords"]
    )
    return df

# ─────────────────────────────────────────────────────────────────
# 3. GENERAR EMBEDDINGS CON OLLAMA
# ─────────────────────────────────────────────────────────────────

EMBED_MODEL = "all-minilm:33m"

def get_embedding(text: str) -> np.ndarray:
    """Genera un embedding para un texto dado usando Ollama."""
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(response["embedding"], dtype=np.float32)

def generate_embeddings(texts: list[str]) -> np.ndarray:
    """Genera embeddings para una lista de textos."""
    print(f"  → Generando {len(texts)} embeddings con {EMBED_MODEL}...")
    embeddings = []
    for i, text in enumerate(texts):
        emb = get_embedding(text)
        embeddings.append(emb)
        print(f"    [{i+1}/{len(texts)}] ✓ dim={len(emb)}")
    return np.vstack(embeddings)

# ─────────────────────────────────────────────────────────────────
# 4. CREAR ÍNDICE FAISS
# ─────────────────────────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Índice FAISS Inner Product (equivale a cosine similarity
    cuando los vectores están normalizados L2).
    """
    dim = embeddings.shape[1]
    # Normalizar para que el producto interno == similitud coseno
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  → Índice FAISS creado: {index.ntotal} vectores, dim={dim}")
    return index

# ─────────────────────────────────────────────────────────────────
# INICIALIZACIÓN AL ARRANCAR
# ─────────────────────────────────────────────────────────────────

print("\n╔══════════════════════════════════════╗")
print("║   Iniciando Job Recommender RAG       ║")
print("╚══════════════════════════════════════╝\n")

print("[1/4] Construyendo DataFrame...")
df = build_dataframe(RAW_CHUNKS)
print(f"      {len(df)} posiciones cargadas.\n")

print("[2/4] Generando embeddings de posiciones...")
job_embeddings = generate_embeddings(df["text_for_embedding"].tolist())
print()

print("[3/4] Creando índice FAISS...")
# Copia para no mutar el array original antes de construir el índice
job_embeddings_norm = job_embeddings.copy()
faiss_index = build_faiss_index(job_embeddings_norm)
print()

print("[4/4] Sistema listo. Levantando FastAPI...\n")

# ─────────────────────────────────────────────────────────────────
# 5. FASTAPI APP
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title="Job Recommender RAG", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Modelos Pydantic ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class JobResult(BaseModel):
    rank: int
    title: str
    experience_level: str
    years_of_experience: str
    skills: str
    responsibilities: str
    keywords: str
    similarity_pct: float

class RecommendationResponse(BaseModel):
    query: str
    top_k: int
    elapsed_ms: float
    results: List[JobResult]

# ── Endpoint: recomendaciones ─────────────────────────────────────

@app.post("/recommend", response_model=RecommendationResponse)
def recommend(req: QueryRequest):
    t0 = time.perf_counter()

    # Embedding de la consulta
    query_emb = get_embedding(req.query).reshape(1, -1)

    # Similitud coseno via sklearn (sobre embeddings originales no normalizados)
    cos_scores = cosine_similarity(query_emb, job_embeddings)[0]  # shape (n_jobs,)

    # Búsqueda FAISS (inner product sobre vectors normalizados)
    query_norm = query_emb.copy()
    faiss.normalize_L2(query_norm)
    k = min(req.top_k, len(df))
    distances, indices = faiss_index.search(query_norm, k)

    results: List[JobResult] = []
    for rank, (idx, _faiss_score) in enumerate(zip(indices[0], distances[0]), start=1):
        row = df.iloc[idx]
        sim_pct = float(cos_scores[idx]) * 100  # porcentaje de similitud coseno real
        results.append(
            JobResult(
                rank=rank,
                title=row["Title"],
                experience_level=row["Experience Level"],
                years_of_experience=row["Years of Experience"],
                skills=row["Skills"],
                responsibilities=row["Responsibilities"],
                keywords=row["Keywords"],
                similarity_pct=round(sim_pct, 2),
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return RecommendationResponse(
        query=req.query,
        top_k=k,
        elapsed_ms=round(elapsed_ms, 2),
        results=results,
    )

# ── Endpoint: info del índice ────────────────────────────────────

@app.get("/index-info")
def index_info():
    return {
        "total_jobs": int(faiss_index.ntotal),
        "embedding_dim": int(faiss_index.d),
        "model": EMBED_MODEL,
        "jobs": df["Title"].tolist(),
    }

# ─────────────────────────────────────────────────────────────────
# 6. FRONTEND EMBEBIDO (HTML + CSS + JS puro, sin librerías)
# ─────────────────────────────────────────────────────────────────

HTML_APP = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Job Recommender · RAG</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=DM+Sans:wght@300;400;500;600&display=swap');

  :root {
    --bg:        #0b0e14;
    --surface:   #111520;
    --border:    #1e2535;
    --accent:    #00e5a0;
    --accent2:   #7b5ea7;
    --text:      #d8dfe8;
    --muted:     #5a6480;
    --danger:    #ff5252;
    --card-bg:   #13182380;
    --radius:    10px;
    --mono:      'Space Mono', monospace;
    --sans:      'DM Sans', sans-serif;
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
  }

  /* ── Header ── */
  header {
    width: 100%;
    padding: 28px 40px 20px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: baseline;
    gap: 16px;
  }
  header h1 {
    font-family: var(--mono);
    font-size: 1.35rem;
    color: var(--accent);
    letter-spacing: -0.03em;
  }
  header span {
    font-size: 0.75rem;
    color: var(--muted);
    font-family: var(--mono);
    background: var(--border);
    padding: 2px 8px;
    border-radius: 4px;
  }

  /* ── Main ── */
  main {
    width: 100%;
    max-width: 960px;
    padding: 40px 24px 80px;
    display: flex;
    flex-direction: column;
    gap: 32px;
  }

  /* ── Search panel ── */
  .search-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 28px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .search-panel label {
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    font-family: var(--mono);
  }
  .search-row {
    display: flex;
    gap: 12px;
    align-items: stretch;
  }
  #query {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    font-family: var(--sans);
    font-size: 0.95rem;
    padding: 12px 16px;
    outline: none;
    transition: border-color 0.2s;
    resize: none;
    min-height: 54px;
  }
  #query:focus { border-color: var(--accent); }

  .controls {
    display: flex;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
  }
  .k-control {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.85rem;
    color: var(--muted);
  }
  #top_k {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--text);
    font-family: var(--mono);
    padding: 6px 10px;
    width: 60px;
    text-align: center;
    outline: none;
  }
  #top_k:focus { border-color: var(--accent); }

  #btn-search {
    background: var(--accent);
    color: #000;
    border: none;
    border-radius: 8px;
    font-family: var(--mono);
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.05em;
    padding: 12px 28px;
    cursor: pointer;
    transition: opacity 0.15s, transform 0.1s;
  }
  #btn-search:hover { opacity: 0.88; }
  #btn-search:active { transform: scale(0.97); }
  #btn-search:disabled { opacity: 0.4; cursor: not-allowed; }

  /* ── Examples ── */
  .examples {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .examples span {
    font-size: 0.72rem;
    color: var(--muted);
    font-family: var(--mono);
    align-self: center;
    margin-right: 4px;
  }
  .chip {
    background: transparent;
    border: 1px solid var(--border);
    border-radius: 20px;
    color: var(--muted);
    font-size: 0.78rem;
    padding: 5px 12px;
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
    font-family: var(--sans);
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }

  /* ── Status bar ── */
  #status {
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--muted);
    min-height: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--accent);
    animation: pulse 1.2s ease-in-out infinite;
    display: none;
  }
  .dot.active { display: inline-block; }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.2; }
  }

  /* ── Results table ── */
  #results-section { display: none; }
  #results-section.visible { display: block; }

  .results-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
  }
  .results-header h2 {
    font-family: var(--mono);
    font-size: 0.85rem;
    color: var(--accent);
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .results-header .meta {
    font-size: 0.75rem;
    color: var(--muted);
    font-family: var(--mono);
  }

  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
  }
  thead {
    background: var(--surface);
    border-bottom: 2px solid var(--border);
  }
  th {
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    padding: 12px 14px;
    text-align: left;
    white-space: nowrap;
  }
  td {
    padding: 14px 14px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
    line-height: 1.5;
  }
  tr:last-child td { border-bottom: none; }
  tr { transition: background 0.1s; }
  tr:hover td { background: #ffffff06; }

  /* Rank badge */
  .rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px; height: 26px;
    border-radius: 50%;
    font-family: var(--mono);
    font-size: 0.75rem;
    font-weight: 700;
    background: var(--border);
    color: var(--muted);
  }
  .rank-badge.top1 { background: var(--accent); color: #000; }
  .rank-badge.top2 { background: var(--accent2); color: #fff; }

  /* Similarity bar */
  .sim-cell { min-width: 120px; }
  .sim-bar-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .sim-bar-bg {
    flex: 1;
    height: 6px;
    background: var(--border);
    border-radius: 3px;
    overflow: hidden;
  }
  .sim-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--accent2), var(--accent));
    transition: width 0.6s cubic-bezier(.22,1,.36,1);
  }
  .sim-pct {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--accent);
    white-space: nowrap;
    min-width: 44px;
    text-align: right;
  }

  /* Level pill */
  .level-pill {
    font-size: 0.7rem;
    font-family: var(--mono);
    padding: 3px 8px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .level-pill.fresher   { background: #163330; color: #00e5a0; }
  .level-pill.mid       { background: #1a1535; color: #9d7fee; }
  .level-pill.senior    { background: #2a1515; color: #ff8a65; }

  /* Skills/kw wrap */
  .tags-wrap { display: flex; flex-wrap: wrap; gap: 4px; max-width: 260px; }
  .tag {
    font-size: 0.68rem;
    background: var(--border);
    color: var(--muted);
    padding: 2px 7px;
    border-radius: 4px;
    font-family: var(--mono);
  }

  /* Responsibilities text */
  .resp-text { color: var(--muted); font-size: 0.82rem; max-width: 280px; }

  /* Error */
  #error-msg {
    background: #1f0d0d;
    border: 1px solid #5c1a1a;
    border-radius: var(--radius);
    color: var(--danger);
    font-family: var(--mono);
    font-size: 0.82rem;
    padding: 14px 18px;
    display: none;
  }
  #error-msg.visible { display: block; }
</style>
</head>
<body>

<header>
  <h1>// JOB RECOMMENDER</h1>
  <span>RAG · FAISS · all-minilm:33m · cosine similarity</span>
</header>

<main>

  <!-- Search panel -->
  <section class="search-panel">
    <label>Describe el perfil o habilidades que buscas</label>

    <textarea id="query" rows="2"
      placeholder="Ej: desarrollador backend con experiencia en Python, APIs REST y Docker..."></textarea>

    <div class="controls">
      <div class="k-control">
        <span>Top K resultados:</span>
        <input type="number" id="top_k" value="5" min="1" max="10"/>
      </div>
      <button id="btn-search" onclick="search()">▶ Buscar</button>
    </div>

    <div class="examples">
      <span>Ejemplos:</span>
      <button class="chip" onclick="fillExample(this)">Python + Machine Learning</button>
      <button class="chip" onclick="fillExample(this)">Cloud infrastructure con Kubernetes</button>
      <button class="chip" onclick="fillExample(this)">Seguridad informática y pentesting</button>
      <button class="chip" onclick="fillExample(this)">Frontend React TypeScript senior</button>
      <button class="chip" onclick="fillExample(this)">Bases de datos y administración SQL</button>
    </div>
  </section>

  <!-- Status -->
  <div id="status">
    <div class="dot" id="dot"></div>
    <span id="status-text">Ingresa una consulta y presiona Buscar.</span>
  </div>

  <!-- Error -->
  <div id="error-msg"></div>

  <!-- Results -->
  <section id="results-section">
    <div class="results-header">
      <h2>Resultados</h2>
      <span class="meta" id="meta-info"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Posición</th>
            <th>Nivel</th>
            <th>Años Exp.</th>
            <th>Skills clave</th>
            <th>Responsabilidades</th>
            <th>Similitud</th>
          </tr>
        </thead>
        <tbody id="table-body"></tbody>
      </table>
    </div>
  </section>

</main>

<script>
  function fillExample(btn) {
    document.getElementById('query').value = btn.textContent;
  }

  function setLoading(on) {
    document.getElementById('btn-search').disabled = on;
    document.getElementById('dot').classList.toggle('active', on);
    document.getElementById('status-text').textContent = on
      ? 'Generando embedding y buscando en índice FAISS...'
      : '';
  }

  function levelClass(level) {
    const l = (level || '').toLowerCase();
    if (l.includes('fresh')) return 'fresher';
    if (l.includes('senior')) return 'senior';
    return 'mid';
  }

  function renderTags(str) {
    const tags = str.split(';').map(s => s.trim()).filter(Boolean).slice(0, 8);
    return '<div class="tags-wrap">' +
      tags.map(t => `<span class="tag">${t}</span>`).join('') +
      (str.split(';').length > 8 ? `<span class="tag">+${str.split(';').length - 8}</span>` : '') +
      '</div>';
  }

  function shortResp(str) {
    const items = str.split(';').map(s => s.trim()).filter(Boolean);
    return `<div class="resp-text">${items.slice(0, 3).join('; ')}${items.length > 3 ? '…' : ''}</div>`;
  }

  function simBar(pct) {
    const w = Math.max(0, Math.min(100, pct));
    return `
      <div class="sim-bar-wrap">
        <div class="sim-bar-bg">
          <div class="sim-bar-fill" style="width:${w}%"></div>
        </div>
        <span class="sim-pct">${pct.toFixed(1)}%</span>
      </div>`;
  }

  function rankBadge(rank) {
    const cls = rank === 1 ? 'top1' : rank === 2 ? 'top2' : '';
    return `<span class="rank-badge ${cls}">${rank}</span>`;
  }

  async function search() {
    const query = document.getElementById('query').value.trim();
    const top_k = parseInt(document.getElementById('top_k').value) || 5;
    const errEl = document.getElementById('error-msg');
    const resEl = document.getElementById('results-section');

    errEl.classList.remove('visible');
    resEl.classList.remove('visible');

    if (!query) {
      document.getElementById('status-text').textContent = '⚠ Ingresa una consulta.';
      return;
    }

    setLoading(true);

    try {
      const res = await fetch('/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k })
      });

      if (!res.ok) throw new Error(`Error del servidor: ${res.status}`);
      const data = await res.json();

      document.getElementById('status-text').textContent =
        `✓ ${data.results.length} resultados — ${data.elapsed_ms} ms`;
      document.getElementById('meta-info').textContent =
        `"${data.query}" · top ${data.top_k} · ${data.elapsed_ms} ms`;

      const tbody = document.getElementById('table-body');
      tbody.innerHTML = data.results.map(r => `
        <tr>
          <td>${rankBadge(r.rank)}</td>
          <td style="font-weight:500;white-space:nowrap">${r.title}</td>
          <td><span class="level-pill ${levelClass(r.experience_level)}">${r.experience_level}</span><br>
              <span style="font-size:0.7rem;color:var(--muted);font-family:var(--mono)">${r.years_of_experience} yrs</span></td>
          <td style="font-family:var(--mono);font-size:0.78rem;color:var(--muted)">${r.years_of_experience}</td>
          <td>${renderTags(r.skills)}</td>
          <td>${shortResp(r.responsibilities)}</td>
          <td class="sim-cell">${simBar(r.similarity_pct)}</td>
        </tr>
      `).join('');

      resEl.classList.add('visible');

    } catch (err) {
      errEl.textContent = '✗ ' + err.message;
      errEl.classList.add('visible');
      document.getElementById('status-text').textContent = 'Error en la búsqueda.';
    } finally {
      setLoading(false);
    }
  }

  // Enter para buscar
  document.getElementById('query').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); search(); }
  });
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def frontend():
    return HTMLResponse(content=HTML_APP)

# ─────────────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("job_recommender:app", host="0.0.0.0", port=8000, reload=False)