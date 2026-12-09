"""Construit le corpus AjiparaAssist (data/ajipara/) à partir des données du PFA AjiparaAssist.

Corpus volontairement hétérogène, comme le demande le sujet « Agent de recherche documentaire » :
  - guide_actifs_dermo.pdf          PDF, une fiche par page (vitamine C, rétinol, SPF, grossesse…)
  - faq_conseils_dermo.md           base interne : 117 questions/réponses de conseil cosmétique (FR + variantes Darija/EN)
  - politique_boutique_ajipara.html page interne : livraison, paiement, authenticité, commandes (réponses réelles WhatsApp)
  - catalogue_<categorie>.md        fiches produits réelles d'ajipara.ma (10 catégories, 340 produits)

Usage :
    python scripts/build_corpus_ajipara.py "C:/Users/Lenovo/Desktop/emsi/5iir/pfa/tester 1/ajiparassist/data"
    python -m docagent.ingest data/ajipara
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ajipara"
GUIDE_SOURCE = Path(__file__).with_name("guide_actifs_source.md")

CATEGORIES = {
    "hydratant": "Hydratants",
    "solaire": "Protections solaires",
    "nettoyant": "Nettoyants",
    "serum": "Sérums",
    "cheveux": "Soins cheveux",
    "bebe": "Bébé et maman",
    "corps": "Soins du corps",
    "yeux": "Contour des yeux",
    "levres": "Soins des lèvres",
    "maquillage": "Maquillage",
}
PRODUCTS_PER_CATEGORY = 40
PRODUCTS_PER_NEW_CATEGORY = 30  # catégories ajoutées : un peu moins de produits (temps d'indexation sur CPU)
NEW_CATEGORIES = {"cheveux", "bebe", "corps", "yeux", "levres", "maquillage"}
SHOP_SECTIONS = ["livraison", "paiement", "authenticite", "boutique", "commande"]
SHOP_TITLES = {
    "livraison": "Livraison", "paiement": "Paiement", "authenticite": "Authenticité des produits",
    "boutique": "Boutique physique", "suivi_commande": "Suivi de commande", "commande": "Passer une commande",
    "disponibilite_introuvable": "Produit introuvable ou en rupture",
}

_EMOJI = re.compile(r"[\u2600-\u27BF\U0001F000-\U0001FAFF\u2713\u2714]")


def clean(text: str) -> str:
    text = _EMOJI.sub("", text or "")
    lines = [ln.strip(" -•\t") for ln in text.splitlines()]
    return " ".join(ln for ln in lines if ln).strip()


def build_guide_pdf() -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    sections = re.split(r"^# ", GUIDE_SOURCE.read_text(encoding="utf-8"), flags=re.M)[1:]
    story = []
    for i, sec in enumerate(sections):
        title, *paras = [p.strip() for p in sec.split("\n\n") if p.strip()]
        title, first = (title.split("\n", 1) + [""])[:2]
        story.append(Paragraph(f"Guide des actifs dermo-cosmétiques — {html.escape(title)}", styles["Title"]))
        story.append(Paragraph("Parapharmacie Riad Mghila · ajipara.ma — document de conseil interne", styles["Italic"]))
        story.append(Spacer(1, 12))
        for p in ([first] if first else []) + paras:
            story.append(Paragraph(html.escape(p), styles["BodyText"]))
            story.append(Spacer(1, 6))
        if i < len(sections) - 1:
            story.append(PageBreak())
    out = OUT / "guide_actifs_dermo.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, title="Guide des actifs dermo-cosmétiques").build(story)
    return out


def build_faq(data_dir: Path) -> Path:
    faq = json.loads((data_dir / "faq_conseils.json").read_text(encoding="utf-8"))
    parts = [
        "# FAQ conseil dermo-cosmétique — AjiparaAssist\n",
        "Base interne de questions fréquentes des clients d'ajipara.ma, avec la réponse de conseil validée. "
        "Conseil cosmétique général : pour un problème médical, orienter vers le pharmacien ou le médecin.\n",
    ]
    for e in faq["entries"]:
        answer = e.get("answers", {}).get("fr")
        if not answer:
            continue
        parts.append(f"## {e['question']}\n")
        parts.append(answer + "\n")
        variants = [v for v in e.get("variants", []) if v][:8]
        if variants:
            parts.append("Autres formulations : " + " ; ".join(variants) + "\n")
    parts.append("Sources des questions : " + ", ".join(faq.get("sources", [])) + "\n")
    out = OUT / "faq_conseils_dermo.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def build_shop_page(data_dir: Path) -> Path:
    faq = json.loads((data_dir / "faq_ajipara.json").read_text(encoding="utf-8"))
    body = [
        "<h1>Politique de la boutique ajipara.ma</h1>",
        "<p>Informations pratiques données aux clients par l'équipe AjiPara (livraison, paiement, commandes). "
        "Règles tirées des réponses réelles de l'équipe sur WhatsApp, septembre et octobre 2026.</p>",
    ]
    for key in SHOP_SECTIONS:
        sec = faq.get(key)
        if not isinstance(sec, dict) or not sec.get("fr"):
            continue
        body.append(f"<h2>{SHOP_TITLES.get(key, key)}</h2>")
        body.append(f"<p>{html.escape(sec['fr'])}</p>")
    page = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Politique de la boutique ajipara.ma</title></head>'
        "<body><main><article>" + "\n".join(body) + "</article></main></body></html>"
    )
    out = OUT / "politique_boutique_ajipara.html"
    out.write_text(page, encoding="utf-8")
    return out


def product_block(p: dict) -> str:
    lines = [f"## {p['name']}"]
    facts = []
    if p.get("marque"):
        facts.append(f"Marque : {p['marque']}")
    if p.get("price_mad"):
        facts.append(f"Prix : {p['price_mad']:.0f} DH")
    facts.append("Disponibilité : en stock" if p.get("in_stock") else "Disponibilité : en rupture de stock")
    lines.append(" · ".join(facts))
    if p.get("skin_types"):
        lines.append("Types de peau : " + ", ".join(p["skin_types"]))
    if p.get("concerns"):
        lines.append("Préoccupations : " + ", ".join(p["concerns"]))
    if p.get("key_ingredients"):
        lines.append("Ingrédients clés : " + ", ".join(p["key_ingredients"]))
    lines.append(clean(p.get("description", "")))
    for label, key in (("Utilisation", "usage"), ("Précautions", "precautions")):
        if clean(p.get(key, "")):
            lines.append(f"{label} : {clean(p[key])}")
    if p.get("contraindications"):
        lines.append("Contre-indications : " + ", ".join(p["contraindications"]))
    lines.append(f"Fiche produit : {p.get('url', '')}")
    return "\n".join(lines)


def build_catalogue(data_dir: Path) -> list[Path]:
    products = json.loads((data_dir / "catalog.json").read_text(encoding="utf-8"))
    outs = []
    for cat, title in CATEGORIES.items():
        pool = [p for p in products if p.get("category") == cat and len(clean(p.get("description", ""))) >= 150]
        # Produits en stock d'abord, ordre pseudo-aléatoire stable (toutes les marques, pas seulement A-B),
        # au plus 4 produits par marque
        pool.sort(key=lambda p: (not p.get("in_stock"), hashlib.sha1(p["id"].encode()).hexdigest()))
        per_brand: dict[str, int] = {}
        picked = []
        for p in pool:
            b = p.get("marque") or "?"
            if per_brand.get(b, 0) >= 4:
                continue
            per_brand[b] = per_brand.get(b, 0) + 1
            picked.append(p)
            if len(picked) >= (PRODUCTS_PER_NEW_CATEGORY if cat in NEW_CATEGORIES else PRODUCTS_PER_CATEGORY):
                break
        text = f"# Catalogue ajipara.ma — {title}\n\nExtrait du catalogue de la parapharmacie en ligne ajipara.ma ({len(picked)} produits).\n\n"
        picked.sort(key=lambda p: ((p.get("marque") or "").lower(), p["name"]))
        text += "\n\n".join(product_block(p) for p in picked) + "\n"
        out = OUT / f"catalogue_{cat}.md"
        out.write_text(text, encoding="utf-8")
        outs.append(out)
    return outs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="Dossier data/ du projet AjiparaAssist (faq_conseils.json, faq_ajipara.json, catalog.json)")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    files = [build_guide_pdf(), build_faq(data_dir), build_shop_page(data_dir), *build_catalogue(data_dir)]
    for f in files:
        print(f"{f.relative_to(ROOT)}  ({f.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
