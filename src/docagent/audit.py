"""Journal des actions (critère A4 : « actions de l'agent journalisées »).

Chaque action — question posée, outil appelé par l'agent, document indexé ou retiré, garde-fou déclenché —
est ajoutée en une ligne JSON dans data/logs/actions.jsonl (AUDIT_LOG). Le fichier est en ajout seul :
on ne réécrit jamais une ligne existante, ce qui permet de relire après coup ce que l'agent a fait.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

_LOCK = threading.Lock()  # l'interface génère les réponses dans des threads : écritures sérialisées
MAX_FIELD_CHARS = 500  # on tronque les longs textes : le journal trace les actions, il ne copie pas le corpus


def log_path() -> Path:
    p = Path(os.getenv("AUDIT_LOG", "data/logs/actions.jsonl"))
    return p if p.is_absolute() else PROJECT_ROOT / p


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_FIELD_CHARS:
        return value[:MAX_FIELD_CHARS] + "…"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v) for v in value]
    return value


def log_action(action: str, actor: str = "system", **details: Any) -> dict[str, Any]:
    """Ajoute une entrée au journal. `actor` : user (personne), agent (outil LLM) ou system."""
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "actor": actor, "action": action}
    entry.update(_clip(details))
    path = log_path()
    line = json.dumps(entry, ensure_ascii=False, default=str)
    with _LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass  # le journal ne doit jamais faire échouer une réponse
    return entry


def read_log(limit: int = 50) -> list[dict[str, Any]]:
    """Les `limit` dernières entrées, la plus récente en premier."""
    path = log_path()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    entries = []
    for ln in reversed(lines):
        try:
            entries.append(json.loads(ln))
        except ValueError:
            continue
    return entries
