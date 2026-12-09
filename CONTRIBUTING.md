# Contribuer

Binôme : Youssef TISAKFI · Mohamed Amine HAIDA. Chacun commite **depuis son propre compte GitHub**.

## Démarrer

```bash
git clone https://github.com/YoussefTisakfi/projet-rag-.git
cd projet-rag-
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install -e .
copy .env.example .env
```

Vérifier son identité Git avant le premier commit :

```bash
git config user.name "Prénom Nom"
git config user.email "adresse-du-compte-github@exemple.com"
```

## Cycle de travail

1. Partir de `main` à jour : `git switch main && git pull`
2. Créer une branche par tâche : `git switch -c feat/memoire-conversation` (`fix/…`, `docs/…`, `test/…`)
3. Commits petits et explicites, en français : `Ajoute la reformulation des questions de suivi`
4. Avant de pousser : `pytest --cov=docagent` et `mypy` doivent passer
5. `git push -u origin <branche>` puis ouvrir une **pull request** vers `main`
6. **L'autre membre relit** la PR (commentaires, puis *Approve*) ; la CI doit être verte
7. Fusion par l'auteur après approbation, puis suppression de la branche

On ne pousse jamais directement sur `main`.

## Répartition indicative (à ajuster par le binôme)

| Membre | Périmètre principal |
|---|---|
| Youssef | Pipeline RAG (recherche hybride, re-ranking, citations), garde-fous, Docker / CI |
| Amine | Interface Streamlit, corpus AjiparaAssist, évaluation (`eval/`), rapport |

Les fiches de suivi hebdomadaires renvoient aux commits et PR de chacun.
