"""Interface Streamlit d'AjiparaAssist, l'agent de recherche documentaire.

Lancer :  streamlit run app.py   (ou double-clic sur lancer_ajiparaassist.bat)
"""

from __future__ import annotations

import base64
import html
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import unquote, urlparse

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from docagent.audit import log_action, read_log  # noqa: E402
from docagent.config import settings  # noqa: E402
from docagent.guardrails import GuardrailError, check_question, check_url, safe_filename  # noqa: E402
from docagent.ingest import ingest_path, ingest_url, read_web_sources  # noqa: E402
from docagent.loaders import SUPPORTED_EXTENSIONS  # noqa: E402
from docagent.questions import all_questions, load_bank, random_question, similar  # noqa: E402
from docagent.rag import finalize, stream_answer, summarize_source  # noqa: E402
from docagent.vectorstore import delete_source, get_vectorstore, list_sources  # noqa: E402

st.set_page_config(page_title="AjiparaAssist · Recherche documentaire", page_icon=str(ROOT / "assets" / "icone.svg"),
                   layout="wide", initial_sidebar_state="expanded")


def _svg_uri(name: str) -> str:
    try:
        return "data:image/svg+xml;base64," + base64.b64encode((ROOT / "assets" / name).read_bytes()).decode()
    except OSError:
        return ""


ICON = _svg_uri("icone.svg")

# ---------------- Feuille de style ----------------
# Direction : « officine moderne ». Vert pharmacie et or de la marque Ajipara sur un papier légèrement chaud,
# titres en Fraunces (serif doux), texte en DM Sans, références présentées comme des fiches.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
  --paper: #f7f6f1; --card: #ffffff; --ink: #10241a; --muted: #5d6b63; --line: #dfe5dc;
  --green: #0a6b33; --green-2: #17a14f; --green-ink: #0b3b24; --mint: #e8f3ec;
  --gold: #e0a80f; --gold-soft: #fbf1d3;
}
html, body { font-family: 'DM Sans', system-ui, sans-serif; }
.block-container { max-width: 1040px; padding-top: 1.6rem; padding-bottom: 7rem; }
h1, h2, h3, .serif { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; }
#MainMenu, footer { visibility: hidden; }

/* ---- Bandeau ---- */
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 28px 30px 24px;
  background: radial-gradient(120% 140% at 100% 0%, #17a14f 0%, #0a6b33 45%, #0b3b24 100%); color: #f4f8f3; }
.hero::after { content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
  background: radial-gradient(circle, rgba(246,197,51,.35), rgba(246,197,51,0) 70%); }
.hero-top { display: flex; align-items: center; gap: 16px; position: relative; z-index: 1; }
.hero-top img { width: 58px; height: 58px; background: #fff; border-radius: 16px; padding: 7px; box-shadow: 0 6px 18px rgba(0,0,0,.18); }
.kicker { font-family: 'JetBrains Mono', monospace; font-size: .7rem; letter-spacing: .14em; text-transform: uppercase; opacity: .85; margin: 0; }
.hero h1 { font-size: 2.35rem; line-height: 1.05; margin: 2px 0 0; padding: 0; color: #fff; font-weight: 650; }
.hero .dek { position: relative; z-index: 1; font-size: 1.02rem; line-height: 1.5; max-width: 720px; margin: 14px 0 18px; color: #dcebe1; }
.stats { position: relative; z-index: 1; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.stat { background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18); border-radius: 14px; padding: 10px 14px; backdrop-filter: blur(4px); }
.stat b { display: block; font-family: 'Fraunces', Georgia, serif; font-size: 1.45rem; font-weight: 650; color: #fff; line-height: 1.15;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stat span { font-size: .74rem; color: #cfe3d6; text-transform: uppercase; letter-spacing: .08em; }
@media (max-width: 760px) { .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } .hero h1 { font-size: 1.9rem; } }

/* ---- Accueil ---- */
.section-title { display: flex; align-items: baseline; justify-content: space-between; margin: 26px 2px 10px; }
.section-title h3 { font-size: 1.25rem; margin: 0; color: var(--ink); }
.section-title small { color: var(--muted); }
.st-key-examples [data-testid="stHorizontalBlock"] { gap: 12px; }
.st-key-examples button { width: 100%; min-height: 96px; text-align: left; justify-content: flex-start; align-items: flex-start;
  background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; color: var(--ink);
  box-shadow: 0 1px 0 rgba(16,36,26,.04); transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease; }
.st-key-examples button:hover { border-color: var(--green-2); transform: translateY(-2px); box-shadow: 0 10px 22px rgba(10,107,51,.10); color: var(--ink); }
.st-key-examples button p, .st-key-examples button div { font-size: .95rem; line-height: 1.4; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; text-align: left; }
.cat { font-family: 'JetBrains Mono', monospace; font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--green); margin: 0 0 6px 2px; }
.how { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 12px; margin-top: 8px; }
.how div { background: var(--mint); border-radius: 14px; padding: 12px 14px; font-size: .88rem; color: var(--green-ink); line-height: 1.45; }
.how b { display: block; font-family: 'Fraunces', Georgia, serif; font-size: 1rem; margin-bottom: 2px; }
@media (max-width: 760px) { .how { grid-template-columns: 1fr; } }

.st-key-similar button, .st-key-qsearch button { width: 100%; text-align: left; justify-content: flex-start; border-radius: 12px;
  background: var(--card); border: 1px solid var(--line); padding: 8px 12px; color: var(--ink); }
.st-key-similar button:hover, .st-key-qsearch button:hover { border-color: var(--green-2); color: var(--green); }
.st-key-similar button p, .st-key-qsearch button p { white-space: normal !important; text-align: left; font-size: .9rem; line-height: 1.35; }
.st-key-random button { border-radius: 999px; background: var(--gold-soft); border: 1px solid #f0d98f; color: #6b4600; }
.bank-count { color: var(--muted); font-size: .8rem; margin: 2px 0 8px; }

/* ---- Conversation ---- */
[data-testid="stChatMessage"] { background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 14px 18px; margin: 10px 0; }
[data-testid="stChatMessage"]:has(.role-user) { background: var(--mint); border-color: #cfe5d6; margin-left: auto; max-width: 82%; width: fit-content; min-width: 40%; }
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { background: var(--green) !important; color: #fff !important; border: none !important; }
[data-testid="stChatMessage"]:has(.role-user) [data-testid^="stChatMessageAvatar"] { background: var(--gold) !important; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { line-height: 1.65; font-size: 1rem; }
.role { font-family: 'JetBrains Mono', monospace; font-size: .66rem; text-transform: uppercase; letter-spacing: .14em; color: var(--muted); margin-bottom: 2px; }
.cite { display: inline-block; min-width: 1.35em; padding: 0 .35em; margin: 0 1px; border-radius: 6px; background: var(--gold-soft);
  color: #8a5a00; font-family: 'JetBrains Mono', monospace; font-size: .74em; font-weight: 600; text-align: center; vertical-align: 1px; }
[data-testid="stChatInput"] { border-radius: 16px; }
[data-testid="stChatInput"] textarea { font-size: 1rem; }

/* ---- Références ---- */
.refs { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 4px; }
@media (max-width: 760px) { .refs { grid-template-columns: 1fr; } }
.ref { min-width: 0; border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; background: #fcfcfa; }
.ref-head { display: flex; align-items: center; gap: 8px; min-width: 0; }
.ref-num { flex: none; width: 24px; height: 24px; border-radius: 7px; background: var(--green); color: #fff; display: grid; place-items: center;
  font-family: 'JetBrains Mono', monospace; font-size: .75rem; font-weight: 600; }
.ref-title { font-weight: 700; font-size: .9rem; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ref-title a { color: var(--green); text-decoration: none; border-bottom: 1px solid rgba(10,107,51,.3); }
.badge { flex: none; font-family: 'JetBrains Mono', monospace; font-size: .62rem; letter-spacing: .08em; text-transform: uppercase;
  padding: 2px 7px; border-radius: 999px; background: var(--mint); color: var(--green); }
.badge.web { background: #e6eefb; color: #2456a6; } .badge.pdf { background: #fdeaea; color: #a32c2c; }
.badge.cat { background: var(--gold-soft); color: #8a5a00; } .badge.page { background: #efe9fb; color: #5b3aa0; }
.ref-meta { display: flex; align-items: center; gap: 8px; margin: 8px 0 6px; font-size: .74rem; color: var(--muted); }
.bar { flex: 1; height: 5px; border-radius: 99px; background: #e9eee7; overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--green-2), var(--green)); border-radius: 99px; }
.ref-ex { font-size: .84rem; line-height: 1.5; color: #3d4a43; display: -webkit-box; -webkit-line-clamp: 5; -webkit-box-orient: vertical; overflow: hidden; }
.note { font-size: .8rem; color: #8a5a00; background: var(--gold-soft); border-radius: 10px; padding: 6px 10px; margin-bottom: 8px; }

/* ---- Barre latérale ---- */
[data-testid="stSidebar"] { background: #fbfbf8; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.side-brand { display: flex; align-items: center; gap: 10px; margin: 0 0 6px; }
.side-brand img { width: 34px; height: 34px; }
.side-brand b { font-family: 'Fraunces', Georgia, serif; font-size: 1.15rem; color: var(--green-ink); }
.side-label { font-family: 'JetBrains Mono', monospace; font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin: 18px 0 6px; }
.lib { list-style: none; padding: 0; margin: 0; }
.lib li { display: flex; align-items: center; gap: 8px; padding: 5px 0; border-bottom: 1px dashed var(--line); font-size: .84rem; min-width: 0; }
.lib li:last-child { border-bottom: none; }
.lib .name { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--ink); }
.lib a { color: var(--ink); text-decoration: none; } .lib a:hover { color: var(--green); }
.chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 2px 0 4px; }
.chip { font-size: .74rem; padding: 3px 9px; border-radius: 999px; background: var(--mint); color: var(--green-ink); }
.chip b { font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- Classement des sources (pour les badges, la bibliothèque et les références) ----------------
CATALOGUE_NAMES = {
    "hydratant": "Hydratants", "solaire": "Protections solaires", "nettoyant": "Nettoyants", "serum": "Sérums",
    "cheveux": "Soins cheveux", "bebe": "Bébé et maman", "corps": "Soins du corps", "yeux": "Contour des yeux",
    "levres": "Soins des lèvres", "maquillage": "Maquillage",
}
DOC_NAMES = {
    "guide_actifs_dermo": "Guide des actifs dermo-cosmétiques", "faq_conseils_dermo": "FAQ conseil dermo-cosmétique",
    "politique_boutique_ajipara": "Politique de la boutique ajipara.ma",
}
KINDS = {  # clé → (libellé du groupe, libellé du badge)
    "pdf": ("Guides PDF", "PDF"), "faq": ("Bases internes", "FAQ"), "page": ("Pages boutique", "Page"),
    "cat": ("Catalogue produits", "Catalogue"), "web": ("Articles web", "Web"), "doc": ("Autres documents", "Doc"),
}


def source_kind(src: str) -> str:
    s = src.lower()
    if s.startswith(("http://", "https://")):
        return "web"
    if s.endswith(".pdf") or s.endswith(".pptx"):
        return "pdf"
    if s.startswith("catalogue_"):
        return "cat"
    if s.startswith("faq"):
        return "faq"
    if s.endswith((".html", ".htm")):
        return "page"
    return "doc"


def pretty_name(src: str) -> str:
    if source_kind(src) == "web":
        u = urlparse(src)
        page = unquote(u.path.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ") or u.netloc
        site = "Wikipédia" if "wikipedia.org" in u.netloc else u.netloc.removeprefix("www.")
        return f"{page} · {site}"
    stem = src.rsplit(".", 1)[0]
    if stem in DOC_NAMES:
        return DOC_NAMES[stem]
    if stem.startswith("catalogue_"):
        return CATALOGUE_NAMES.get(stem.removeprefix("catalogue_"), stem.removeprefix("catalogue_").capitalize())
    return stem.replace("_", " ").capitalize()


def cite_html(text: str) -> str:
    """Échappe le HTML du modèle puis met en forme les appels de note [1], [2, 3]."""
    safe = html.escape(text, quote=False)
    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]",
                  lambda m: "".join(f'<span class="cite">{n.strip()}</span>' for n in m.group(1).split(",")), safe)


@st.cache_resource(show_spinner="Chargement des modèles (1re fois : 1 à 3 minutes sur CPU)…")
def load_models() -> str | None:
    """Exécuté une seule fois par session serveur : les questions suivantes ne paient plus le chargement."""
    from docagent.llm import warm_up as warm_up_llm
    from docagent.vectorstore import warm_up as warm_up_search

    warm_up_search()
    try:
        return warm_up_llm()  # message si repli sur le modèle de secours
    except Exception as exc:  # Ollama arrêté ou injoignable : l'interface reste utilisable (mode Holler)
        log_action("error", where="warm_up", error=f"{type(exc).__name__}: {exc}")
        return (f"Le serveur de modèles (Ollama) est injoignable ({type(exc).__name__}). Les modes Directe et "
                "Approfondie échoueront tant qu'il n'est pas lancé (« ollama serve ») ; le mode Holler fonctionne.")


fallback_note = load_models()


@st.cache_resource(show_spinner=False)
def load_holler():
    """Holler : notre petit LLM entraîné de zéro (models/holler/). None s'il n'a pas encore été entraîné."""
    from docagent.holler import Holler

    return Holler.load() if Holler.available() else None


def passage_count() -> int:
    try:
        return len(get_vectorstore().get(include=[])["ids"])
    except Exception:
        return 0


def render_refs(items, note: str = "") -> str:
    """Références sous forme de fiches : type, titre (lien pour le web), page, pertinence, extrait."""
    cards = []
    for c in items:
        kind = source_kind(c.source)
        name = html.escape(pretty_name(c.source)) + (f" · p. {c.page}" if c.page else "")
        title = f'<a href="{html.escape(c.source)}" target="_blank">{name}</a>' if kind == "web" else name
        excerpt = html.escape(c.excerpt[:700])
        pct = max(4, min(100, int(round(c.score * 100))))
        cards.append(
            f'<div class="ref"><div class="ref-head"><span class="ref-num">{c.number}</span>'
            f'<span class="ref-title" title="{html.escape(c.label)}">{title}</span>'
            f'<span class="badge {kind}">{KINDS[kind][1]}</span></div>'
            f'<div class="ref-meta"><span>pertinence</span><span class="bar"><i style="width:{pct}%"></i></span>'
            f'<span>{c.score:.2f}</span></div><div class="ref-ex">{excerpt}</div></div>'
        )
    head = f'<div class="note">{html.escape(note)}</div>' if note else ""
    return head + f'<div class="refs">{"".join(cards)}</div>'


@st.cache_resource
def get_jobs() -> dict:
    """Réponses en cours de génération, partagées entre les relances du script (clé = id de tâche)."""
    return {}


def _run_job(job: dict, question: str, mode: str, src: str | None, history: list) -> None:
    try:
        if mode == "Holler":
            holler = load_holler()
            if holler is None:
                raise RuntimeError("Holler n'est pas entraîné : lancez « python -m docagent.holler.train ».")
            job["stage"] = "Holler rédige"
            check_question(question)
            h = holler.answer(question)
            log_action("holler.answer", actor="agent", question=question, source=h.source,
                       refused=h.refused, confidence=round(h.confidence, 3), seconds=round(h.seconds, 2))
            details = (f"- Source : {html.escape(h.citation)}\n" if h.citation else "- Aucune source : question non apprise\n")
            details += f"- Confiance : {h.confidence:.0%} · temps : {h.seconds:.2f} s\n"
            details += "- Modèle : Holler, entraîné de zéro sur les 117 questions de la FAQ"
            job["result"] = (h.text, details, "Holler · source et confiance")
        elif mode == "Directe":
            job["stage"] = "Recherche hybride dans le corpus"
            retrieved, chunks = stream_answer(question, source=src)
            job["stage"] = "Rédaction de la réponse"
            for piece in chunks:
                job["text"] += piece
            ans = finalize(question, job["text"], retrieved)
            shown = ans.citations or ans.retrieved
            note = ""
            if ans.citations_inferred and ans.citations:
                note = "Le modèle n'a pas cité ses sources : passages rattachés automatiquement."
            elif not ans.citations and ans.retrieved:
                note = "Aucune citation dans la réponse. Passages consultés :"
            job["result"] = (ans.text, render_refs(shown, note) if shown else "", f"Sources ({len(shown)})")
        else:
            from docagent.agent import run_agent

            job["stage"] = "Recherche approfondie (plusieurs minutes)"
            out = run_agent(question, history)
            trace = "\n".join(f"- `{t['tool']}` {t['args']}" for t in out["trace"]) or "_Aucun outil appelé._"
            job["result"] = (out["answer"], trace, f"Démarche de l'agent ({len(out['trace'])} étapes)")
    except GuardrailError as exc:  # entrée refusée : message clair, sans trace technique
        job["error"] = str(exc)
    except Exception as exc:  # affiché à l'utilisateur au lieu d'une réponse vide
        log_action("error", mode=mode, question=question, error=f"{type(exc).__name__}: {exc}")
        job["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        job["done"] = True


def start_job(question: str, mode: str, src: str | None, history: list) -> str:
    job_id = uuid.uuid4().hex
    job = {"text": "", "stage": "Démarrage", "done": False, "error": None, "result": None, "started": time.time()}
    get_jobs()[job_id] = job
    threading.Thread(target=_run_job, args=(job, question, mode, src, history), daemon=True).start()
    return job_id


sources = list_sources()
from docagent.llm import active_model_name  # noqa: E402

model_name = active_model_name()
groups: dict[str, list[str]] = {}
for s in sources:
    groups.setdefault(source_kind(s), []).append(s)
n_web = len(groups.get("web", []))

# ---------------- Bandeau ----------------
st.markdown(
    f"""
<div class="hero">
  <div class="hero-top">
    {f'<img src="{ICON}" alt="">' if ICON else ''}
    <div><p class="kicker">EMSI · 5IIR · IA-DEV · Agent de recherche documentaire</p>
    <h1>AjiparaAssist</h1></div>
  </div>
  <p class="dek">Posez une question sur la dermo-cosmétique, le catalogue ou la boutique ajipara.ma.
  L'agent cherche dans les guides, la FAQ, les fiches produits et les articles web, puis répond en citant ses sources.</p>
  <div class="stats">
    <div class="stat"><b>{len(sources)}</b><span>documents</span></div>
    <div class="stat"><b>{passage_count()}</b><span>passages indexés</span></div>
    <div class="stat"><b>{n_web}</b><span>articles web</span></div>
    <div class="stat"><b title="{html.escape(model_name)}">{html.escape(model_name)}</b><span>modèle local</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if fallback_note:
    st.warning(fallback_note, icon=":material/memory:")

# ---------------- Barre latérale : bibliothèque et réglages ----------------
with st.sidebar:
    st.markdown(f'<div class="side-brand">{f"<img src={chr(34)}{ICON}{chr(34)} alt={chr(34)}{chr(34)}>" if ICON else ""}'
                f'<b>Bibliothèque</b></div>', unsafe_allow_html=True)
    if sources:
        chips = "".join(f'<span class="chip"><b>{len(v)}</b> {KINDS[k][1]}</span>' for k, v in groups.items())
        st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)
        for kind in ["pdf", "faq", "page", "cat", "web", "doc"]:
            items = groups.get(kind)
            if not items:
                continue
            with st.expander(f"{KINDS[kind][0]} ({len(items)})", expanded=kind in {"pdf", "faq", "page"}):
                lis = []
                for s in items:
                    label = html.escape(pretty_name(s))
                    inner = f'<a href="{html.escape(s)}" target="_blank">{label}</a>' if kind == "web" else label
                    lis.append(f'<li><span class="name" title="{html.escape(s)}">{inner}</span>'
                               f'<span class="badge {kind}">{KINDS[kind][1]}</span></li>')
                st.markdown(f'<ul class="lib">{"".join(lis)}</ul>', unsafe_allow_html=True)

        st.markdown('<p class="side-label">Actions sur un document</p>', unsafe_allow_html=True)
        selected = st.selectbox("Document", sources, format_func=pretty_name, key="doc_action", label_visibility="collapsed")
        c1, c2 = st.columns(2)
        if c1.button("Résumer", icon=":material/summarize:", use_container_width=True):
            st.session_state["summary"] = (selected, None)
        if c2.button("Retirer", icon=":material/delete:", use_container_width=True, help="Retire le document de l'index"):
            st.session_state["confirm_delete"] = selected
        # Garde-fou : une action qui modifie l'index demande une validation explicite
        pending_delete = st.session_state.get("confirm_delete")
        if pending_delete:
            st.warning(f"Retirer « {pretty_name(pending_delete)} » de l'index ? Ses passages ne seront plus cités.")
            d1, d2 = st.columns(2)
            if d1.button("Confirmer", type="primary", use_container_width=True):
                delete_source(pending_delete, actor="user")
                del st.session_state["confirm_delete"]
                st.rerun()
            if d2.button("Annuler", use_container_width=True):
                log_action("index.delete_cancelled", actor="user", source=pending_delete)
                del st.session_state["confirm_delete"]
                st.rerun()
    else:
        st.caption("Aucun document indexé pour l'instant.")

    st.markdown('<p class="side-label">Banque de questions</p>', unsafe_allow_html=True)
    bank = load_bank()
    st.markdown(f'<p class="bank-count">{len(all_questions(bank))} questions prêtes, ou tapez la vôtre en bas de page.</p>',
                unsafe_allow_html=True)
    qsearch = st.text_input("Chercher une question", placeholder="ex. solaire peau grasse, rétinol, livraison…",
                            label_visibility="collapsed")
    if qsearch.strip():
        hits = similar(qsearch, k=8, bank=bank)
        with st.container(key="qsearch"):
            if not hits:
                st.caption("Aucune question proche. Posez-la directement dans la barre en bas : l'agent cherche dans tout le corpus.")
            for i, (theme, q) in enumerate(hits):
                if st.button(q, key=f"qs-{i}", help=theme):
                    st.session_state["ask"] = q
                    st.rerun()

    st.markdown('<p class="side-label">Nourrir l\'agent</p>', unsafe_allow_html=True)
    with st.expander("Ajouter des fichiers ou des liens", icon=":material/add_circle:"):
        uploads = st.file_uploader("Fichiers (PDF, PowerPoint, Markdown, HTML, TXT)",
                                   type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], accept_multiple_files=True)
        if uploads and st.button("Indexer les fichiers", type="primary", use_container_width=True):
            settings.docs_dir.mkdir(parents=True, exist_ok=True)
            with st.spinner("Indexation en cours…"):
                for f in uploads:
                    try:
                        name = safe_filename(f.name, set(SUPPORTED_EXTENSIONS), size=f.size)
                    except GuardrailError as exc:
                        log_action("guardrail.upload_refused", actor="user", file=f.name, reason=str(exc))
                        st.error(f"{f.name} : {exc}")
                        continue
                    dest = settings.docs_dir / name
                    dest.write_bytes(f.getbuffer())
                    total, added = ingest_path(dest, actor="user")
                    st.success(f"{name} : {added} nouveaux passages ({total} au total)")
            st.rerun()

        links = st.text_area("Liens web (un par ligne)", placeholder="https://fr.wikipedia.org/wiki/Niacinamide", height=90)
        keep = st.checkbox("Garder ces liens dans data/sources_web.txt", value=True,
                           help="Ils seront réindexés automatiquement aux prochains lancements.")
        if links.strip() and st.button("Vérifier les liens", use_container_width=True):
            ok_urls, refused = [], []
            for u in (ln.strip() for ln in links.splitlines()):
                if not u:
                    continue
                try:
                    ok_urls.append(check_url(u))
                except GuardrailError as exc:
                    refused.append(str(exc))
                    log_action("guardrail.url_refused", actor="user", url=u, reason=str(exc))
            st.session_state["pending_urls"] = (ok_urls, refused)
        ok_urls, refused = st.session_state.get("pending_urls", ([], []))
        for r in refused:
            st.error(r)
        if ok_urls:
            st.info("À indexer :\n" + "\n".join(f"- {u}" for u in ok_urls))
        if ok_urls and st.button(f"Confirmer l'indexation ({len(ok_urls)})", type="primary", use_container_width=True):
            urls = ok_urls
            st.session_state.pop("pending_urls", None)
            known = set(read_web_sources())
            with st.spinner(f"Téléchargement et indexation de {len(urls)} lien(s)…"):
                for u in urls:
                    try:
                        total, added = ingest_url(u, actor="user")
                        st.success(f"{pretty_name(u)} : {added} nouveaux passages")
                        if keep and u not in known:
                            with settings.web_sources.open("a", encoding="utf-8") as fh:
                                fh.write(u + "\n")
                    except Exception as exc:
                        st.error(f"{u} : {exc}")

    st.markdown('<p class="side-label">Réponse</p>', unsafe_allow_html=True)
    mode = st.segmented_control("Mode", ["Directe", "Approfondie", "Holler"], default="Directe", label_visibility="collapsed") or "Directe"
    st.caption("Directe : une recherche, une réponse sourcée. Approfondie : l'agent cherche plusieurs fois et résume (plus lent). "
               "Holler : notre modèle entraîné de zéro sur la FAQ, répond en 1 à 2 s.")
    filter_source = st.selectbox("Limiter à un document", ["Tous les documents"] + sources,
                                 format_func=lambda s: s if s == "Tous les documents" else pretty_name(s))
    if st.session_state.get("messages") and st.button("Nouvelle conversation", icon=":material/restart_alt:", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    with st.expander("Détails techniques", icon=":material/tune:"):
        st.markdown(
            f"- LLM : `{settings.llm_provider}` / `{model_name}`\n"
            f"- Embeddings : `{settings.embedding_model}`\n"
            f"- Recherche : {'hybride BM25 + vecteurs (RRF)' if settings.hybrid_search else 'vectorielle'}\n"
            f"- Re-ranking : `{settings.rerank_model or 'désactivé'}`\n"
            f"- Passages par réponse : {settings.top_k} (sur {settings.fetch_k} candidats)\n"
            f"- Collection : `{settings.collection_name}`"
        )
    with st.expander("Journal des actions", icon=":material/history:"):
        entries = read_log(15)
        if not entries:
            st.caption("Aucune action enregistrée.")
        for e in entries:
            what = e.get("question") or e.get("query") or e.get("source") or e.get("url") or e.get("path") or ""
            st.markdown(f"`{e['ts'][11:19]}` **{e['action']}** · {e['actor']}  \n{html.escape(str(what))[:120]}")
        st.caption("Fichier complet : data/logs/actions.jsonl")

# ---------------- Résumé demandé ----------------
if "summary" in st.session_state:
    s, text = st.session_state["summary"]
    if text is None:
        with st.status(f"Résumé de {pretty_name(s)}…", expanded=True) as status:
            st.caption("Sur CPU, compter 1 à 2 min par étape. Le résultat est ensuite mis en cache.")
            text = summarize_source(s, on_progress=lambda msg: status.update(label=msg))
            status.update(label=f"Résumé de {pretty_name(s)} prêt", state="complete", expanded=False)
        st.session_state["summary"] = (s, text)
    with st.container(border=True):
        st.markdown(f'<p class="cat">Résumé · {KINDS[source_kind(s)][1]}</p>'
                    f'<h3 class="serif" style="margin-top:0">{html.escape(pretty_name(s))}</h3>', unsafe_allow_html=True)
        st.markdown(text)
        if st.button("Fermer le résumé", icon=":material/close:"):
            del st.session_state["summary"]
            st.rerun()

# ---------------- Conversation ----------------
st.session_state.setdefault("messages", [])
AVATARS = {"user": ":material/person:", "assistant": ":material/spa:"}
ROLES = {"user": "Vous", "assistant": "AjiparaAssist"}
bank = load_bank()

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(f'<div class="role role-{msg["role"]}">{ROLES[msg["role"]]}</div>', unsafe_allow_html=True)
        if msg["role"] == "assistant":
            st.markdown(cite_html(msg["content"]), unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(msg.get("sources_title", "Sources"), icon=":material/library_books:"):
                st.markdown(msg["sources"], unsafe_allow_html=True)

# La génération tourne dans un thread de fond, hors du script Streamlit : un clic ailleurs dans la page
# relance le script mais n'interrompt plus la réponse, qui est reprise là où elle en est.
job_id = st.session_state.get("pending")
busy = job_id is not None

question = st.chat_input(
    "Réponse en cours de rédaction…" if busy else "Posez n'importe quelle question : actif, produit, livraison… (FR, EN ou Darija)",
    disabled=busy,
) or (None if busy else st.session_state.pop("ask", None))

# Questions similaires sous la dernière réponse : piochées dans la banque par BM25 (question + début de réponse)
msgs = st.session_state["messages"]
if msgs and msgs[-1]["role"] == "assistant" and not busy and not question:
    last_q = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    asked = {m["content"] for m in msgs if m["role"] == "user"}
    sims = similar(last_q + " " + msgs[-1]["content"][:300], k=4, exclude=asked, bank=bank)
    if sims:
        st.markdown('<p class="cat" style="margin-top:6px">Questions similaires</p>', unsafe_allow_html=True)
        with st.container(key="similar"):
            cols = st.columns(2)
            for i, (theme, q) in enumerate(sims):
                if cols[i % 2].button(q, key=f"sim-{i}", help=theme):
                    question = q

if not st.session_state["messages"] and not question and not busy:
    n_q = len(all_questions(bank))
    st.markdown(f'<div class="section-title"><h3>Par où commencer ?</h3><small>{n_q} questions prêtes · '
                'ou écrivez la vôtre en bas</small></div>', unsafe_allow_html=True)
    themes = list(bank)
    theme = st.pills("Thème", themes, default=themes[0] if themes else None, label_visibility="collapsed") or (themes[0] if themes else None)
    with st.columns([1.3, 5])[0], st.container(key="random"):
        if st.button("Au hasard", icon=":material/casino:", use_container_width=True):
            pick = random_question(bank)
            if pick:
                question = pick[1]
    with st.container(key="examples"):
        qs = bank.get(theme, [])[:9] if theme else []
        for row in range(0, len(qs), 3):
            cols = st.columns(3)
            for col, q in zip(cols, qs[row:row + 3]):
                with col:
                    if st.button(q, key=f"ex-{theme}-{row}-{q[:14]}"):
                        question = q
    st.markdown(
        '<div class="how"><div><b>1 · Recherche hybride</b>Les mots exacts (BM25) et le sens (vecteurs E5) '
        'sont combinés, puis reclassés.</div><div><b>2 · Réponse sourcée</b>Le modèle local rédige uniquement à partir '
        'des extraits trouvés et numérote ses sources.</div><div><b>3 · Vérifiable</b>Chaque source affiche le document, '
        'la page, la pertinence et l\'extrait utilisé.</div></div>',
        unsafe_allow_html=True,
    )

if question and not busy:
    try:
        question = check_question(question)
    except GuardrailError as exc:  # question vide ou trop longue : refusée avant d'appeler le modèle
        log_action("guardrail.question_refused", actor="user", reason=str(exc))
        st.error(str(exc))
        st.stop()
    src = None if filter_source == "Tous les documents" else filter_source
    history = [(m["role"], m["content"]) for m in st.session_state["messages"]][-6:]
    st.session_state["messages"].append({"role": "user", "content": question})
    st.session_state["pending"] = start_job(question, mode, src, history)
    st.rerun()

if busy:
    job = get_jobs().get(job_id)
    if job is None:  # serveur redémarré entre-temps : la réponse est perdue
        del st.session_state["pending"]
        st.rerun()
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.markdown(f'<div class="role">{ROLES["assistant"]}</div>', unsafe_allow_html=True)
        status = st.empty()
        body = st.empty()
        start = job["started"]
        while not job["done"]:
            elapsed = int(time.time() - start)
            status.caption(f":material/progress_activity: {job['stage']} · {elapsed} s")
            if job["text"]:
                body.markdown(cite_html(job["text"]) + " ▍", unsafe_allow_html=True)
            time.sleep(0.5)
    if job["error"]:
        content, sources_md, sources_title = f"La génération a échoué : {job['error']}", "", ""
    else:
        content, sources_md, sources_title = job["result"]
    st.session_state["messages"].append(
        {"role": "assistant", "content": content, "sources": sources_md, "sources_title": sources_title}
    )
    del st.session_state["pending"]
    get_jobs().pop(job_id, None)
    st.rerun()
