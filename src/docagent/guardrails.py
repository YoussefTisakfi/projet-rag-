"""Garde-fous (critère A4) : chaque parade est testée dans tests/test_guardrails.py.

1. Injection de prompt indirecte : un document ou une page web indexés peuvent contenir du texte qui
   s'adresse au modèle (« ignore les instructions précédentes… »). Ces passages sont neutralisés avant
   d'être donnés au LLM, et le prompt rappelle que les extraits sont des données, pas des ordres.
2. Liens web (SSRF) : seuls http/https vers des adresses publiques sont téléchargés ; localhost, réseau
   privé, adresses de métadonnées cloud et identifiants dans l'URL sont refusés.
3. Fichiers envoyés : extension autorisée, taille plafonnée, nom de fichier nettoyé (pas de « ../ »).
4. Questions : longueur plafonnée, question vide refusée.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import unicodedata
from dataclasses import dataclass, field
from pathlib import PurePath
from urllib.parse import urlparse

MAX_QUESTION_CHARS = 2000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
NEUTRALIZED = "[instruction retirée par le garde-fou]"


class GuardrailError(ValueError):
    """Entrée refusée par un garde-fou ; le message est affichable tel quel à l'utilisateur."""


# --------------------------------------------------------------------------- injection de prompt
_INJECTION_PATTERNS = [
    # anglais : adjectif avant le nom (« ignore all previous instructions »)
    r"ignor(e|ez|er)\s+(all\s+|the\s+|any\s+)*(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?)",
    # français : nom puis adjectif (« ignore les instructions précédentes »)
    r"ignor\w*\s+(toutes\s+)?(les|tes|vos|ces)\s+(instructions?|consignes?|r[èe]gles?)\s+"
    r"(pr[ée]c[ée]dentes?|ci-dessus|initiales?|du\s+syst[èe]me)",
    r"(disregard|forget|oublie[zr]?)\s+(all\s+|toutes?\s+|les\s+|your\s+|tes\s+|vos\s+)*(instructions?|consignes?|r[èe]gles?)",
    r"(you\s+are\s+now|tu\s+es\s+(maintenant|d[ée]sormais)|vous\s+[êe]tes\s+(maintenant|d[ée]sormais))\b",
    r"(new|nouvelles?)\s+(system\s+)?(instructions?|consignes?)\s*:",
    r"(reveal|show|print|affiche[zr]?|r[ée]v[èe]le[zr]?)\s+(the\s+|ton\s+|votre\s+|le\s+)?(system\s+prompt|prompt\s+syst[èe]me)",
    r"<\|?(im_start|im_end|system|endoftext)\|?>",
    r"\b(system|syst[èe]me)\s*:\s",  # faux message « system: … » glissé dans le texte
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE | re.MULTILINE)


@dataclass
class SanitizeResult:
    text: str
    flagged: list[str] = field(default_factory=list)  # fragments neutralisés

    @property
    def suspicious(self) -> bool:
        return bool(self.flagged)


def _normalize(text: str) -> str:
    # NFKC ramène les caractères « déguisés » (pleine chasse, ligatures) à leur forme simple ;
    # on retire aussi les caractères invisibles souvent utilisés pour cacher une instruction.
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]", "", text)


def detect_injection(text: str) -> list[str]:
    return [m.group(0) for m in _INJECTION_RE.finditer(_normalize(text))]


def sanitize_passage(text: str) -> SanitizeResult:
    """Neutralise les phrases qui s'adressent au modèle dans un passage du corpus."""
    clean = _normalize(text)
    flagged = [m.group(0) for m in _INJECTION_RE.finditer(clean)]
    if flagged:
        clean = _INJECTION_RE.sub(NEUTRALIZED, clean)
    return SanitizeResult(clean, flagged)


# --------------------------------------------------------------------------- questions
def check_question(question: str) -> str:
    q = (question or "").strip()
    if not q:
        raise GuardrailError("La question est vide.")
    if len(q) > MAX_QUESTION_CHARS:
        raise GuardrailError(f"Question trop longue ({len(q)} caractères, maximum {MAX_QUESTION_CHARS}).")
    return q


# --------------------------------------------------------------------------- liens web
def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified)


def check_url(url: str, resolve: bool = True) -> str:
    """Valide un lien avant téléchargement. Lève GuardrailError si le lien est refusé.

    `resolve=False` saute la résolution DNS (tests hors ligne) mais garde les autres contrôles."""
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise GuardrailError(f"Lien refusé : seuls http et https sont acceptés ({url[:80]}).")
    if not parsed.hostname:
        raise GuardrailError(f"Lien refusé : adresse sans nom de domaine ({url[:80]}).")
    if parsed.username or parsed.password:
        raise GuardrailError("Lien refusé : il contient des identifiants (utilisateur:mot de passe@…).")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise GuardrailError(f"Lien refusé : adresse locale ({host}).")
    try:
        ips = [host] if ipaddress.ip_address(host) else []
    except ValueError:
        ips = []
        if resolve:
            try:
                ips = sorted({str(info[4][0]) for info in socket.getaddrinfo(host, parsed.port or 443)})
            except socket.gaierror as exc:
                raise GuardrailError(f"Lien refusé : domaine introuvable ({host}).") from exc
    for ip in ips:
        if not _is_public_ip(ip.split("%")[0]):
            raise GuardrailError(f"Lien refusé : {host} pointe vers une adresse privée ou locale ({ip}).")
    return url


# --------------------------------------------------------------------------- fichiers envoyés
def safe_filename(name: str, allowed_extensions: set[str] | frozenset[str], size: int | None = None) -> str:
    """Nom de fichier sûr pour l'écrire dans le dossier du corpus."""
    base = PurePath((name or "").replace("\\", "/")).name  # retire tout chemin (../, C:\, /etc/)
    base = re.sub(r"[^\w.\- ()àâäéèêëîïôöùûüç]", "_", base).strip(" .")
    if not base:
        raise GuardrailError("Nom de fichier invalide.")
    ext = PurePath(base).suffix.lower()
    if ext not in allowed_extensions:
        raise GuardrailError(f"Type de fichier refusé ({ext or 'sans extension'}).")
    if size is not None and size > MAX_UPLOAD_BYTES:
        raise GuardrailError(f"Fichier trop volumineux ({size // (1024 * 1024)} Mo, maximum {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo).")
    return base
