# AjiparaAssist — Agent de recherche documentaire (RAG)

Projet final IA-DEV — EMSI 5IIR · Binôme : Youssef TISAKFI & Mohamed Amine HAIDA
Sujet n°1 de la liste « Projets agents IA » : *Agent de recherche documentaire* (catégorie Connaissance et RAG).

Interroger en langage naturel un corpus de documents hétérogènes (PDF, articles web, pages internes)
et obtenir des **réponses sourcées**, des **résumés** de sources et des **références précises** (fichier, page).

**Cas d'application : AjiparaAssist**, notre PFA. Le corpus est la documentation dermo-cosmétique de la
parapharmacie en ligne [ajipara.ma](https://ajipara.ma) (Riad Mghila), construite à partir des données réelles du PFA :

| Document | Format | Contenu |
|---|---|---|
| `guide_actifs_dermo.pdf` | PDF, 9 pages | Fiches conseil : vitamine C, niacinamide, acide hyaluronique, rétinol, SPF, acné, peau atopique, taches, grossesse |
| `faq_conseils_dermo.md` | Base interne | 117 questions fréquentes de clients avec la réponse de conseil (formulations FR, EN et Darija) |
| `politique_boutique_ajipara.html` | Page web interne | Livraison, paiement, authenticité, commandes (réponses réelles de l'équipe) |
| `catalogue_*.md` (10 fichiers) | Catalogue | 340 fiches produits réelles : hydratants, solaires, nettoyants, sérums, cheveux, bébé, corps, yeux, lèvres, maquillage |
| `data/sources_web.txt` | Liens web | 85 articles Wikipédia : problèmes de peau, actifs et ingrédients, filtres solaires, produits marocains (argan, ghassoul, savon noir)… Chaque page est limitée à 8 000 caractères (`WEB_MAX_CHARS`) |
| `data/questions.json` | Banque de questions | 85 questions classées par thème : accueil, recherche de questions et « questions similaires » de l'interface |

Le corpus de cours IA-DEV (`data/docs/`) reste utilisable : `DOCS_DIR=data/docs` et `COLLECTION_NAME=documents` dans `.env`.

## Démarrage en une commande (Docker)

Sur une machine vierge où seul Docker est installé :

```bash
git clone <url-du-dépôt> && cd <dossier>
docker compose up --build
```

Puis ouvrir http://localhost:8501. Le service `ollama-pull` télécharge les modèles (qwen2.5:7b et llama3.2, ~6 Go)
une seule fois ; l'application indexe le corpus `data/ajipara/` au démarrage (seuls les nouveaux passages sont
vectorisés), puis lance l'interface. Les lancements suivants réutilisent les volumes Docker.

| Variable | Défaut | Rôle |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Modèle principal (`OLLAMA_MODEL=llama3.2 docker compose up` sur une machine avec peu de RAM) |
| `INGEST_WEB` | `0` | `1` = indexer aussi les ~85 articles de `data/sources_web.txt` (20 à 30 min sur CPU la première fois) |

Configuration conseillée : 16 Go de RAM (qwen2.5:7b) ou 8 Go (llama3.2). Pas de GPU nécessaire.

## Architecture

```
            ┌──────────── Ingestion ────────────┐
 PDF / MD / │ loaders.py → chunking.py →        │
 HTML / URL │ embeddings (E5) → ChromaDB         │
            └───────────────────────────────────┘
                              │
 Question ──► recherche top-k (vectorstore.py) ──► LLM (llm.py) ──► réponse + citations [n]
                              │
            Mode agent (agent.py, LangGraph ReAct) :
            outils search_documents · list_documents · summarize_document (lecture seule)

 Garde-fous (guardrails.py) : question vérifiée → passages nettoyés (anti-injection) → liens filtrés (SSRF)
 Journal (audit.py) : chaque question, outil appelé, indexation ou suppression → data/logs/actions.jsonl
```

Parcours d'une requête (mode Directe) : `check_question` → recherche hybride (BM25 + vecteurs, fusion RRF)
→ re-ranking cross-encoder (top 4) → passages nettoyés par `sanitize_passage` et numérotés → LLM → citations
extraites (ou rattachées par recouvrement lexical si le modèle oublie) → entrée `rag.answer` dans le journal.

| Fichier | Rôle |
|---|---|
| `src/docagent/loaders.py` | Chargement PDF (page par page), PowerPoint (diapositive par diapositive), Markdown/TXT, HTML, URL |
| `src/docagent/chunking.py` | Découpage récursif avec chevauchement + ids stables (pas de doublons) |
| `src/docagent/vectorstore.py` | Embeddings HuggingFace (E5 multilingue) + ChromaDB persistant, recherche hybride + re-ranking |
| `src/docagent/hybrid.py` | Recherche hybride : BM25 (mots-clés exacts) + vecteurs, fusion Reciprocal Rank Fusion |
| `scripts/build_corpus_ajipara.py` | Construit le corpus AjiparaAssist (`data/ajipara/`) depuis les données du PFA |
| `src/docagent/rag.py` | Réponse sourcée `[1][2]`, résumé (map-reduce pour les longs documents) |
| `src/docagent/agent.py` | Agent à outils (boucle ReAct LangGraph) |
| `src/docagent/llm.py` | Ollama (local) ou Claude (API), via `LLM_PROVIDER` ; repli automatique sur un modèle plus léger |
| `src/docagent/guardrails.py` | Garde-fous : anti-injection de prompt, filtrage des liens (SSRF), fichiers envoyés, questions |
| `src/docagent/audit.py` | Journal des actions en JSON Lines (`data/logs/actions.jsonl`) |
| `Dockerfile`, `docker-compose.yml` | Image de l'application + service Ollama : lancement en une commande |
| `.github/workflows/ci.yml` | CI : tests + couverture (seuil 70 %), mypy, construction de l'image Docker |
| `src/docagent/holler/` | **Holler** : petit LLM entraîné de zéro sur la FAQ (mode « Holler » de l'interface) |
| `app.py` | Interface Streamlit : ajout de fichiers/URL, questions, références, résumé |
| `.streamlit/config.toml` | Thème de l'interface (couleurs, polices) |
| `eval/evaluate.py` | Évaluation : retrieval hit@k, précision des citations, refus hors corpus |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.lock.txt   # versions figées (requirements.txt : bornes larges)
pip install -e .
copy .env.example .env
```

LLM local (par défaut) : installer [Ollama](https://ollama.com) puis télécharger un modèle qui gère les outils :

```bash
ollama pull qwen2.5:7b    # par défaut : ~5 Go de RAM libre nécessaires
ollama pull llama3.2      # alternative légère (2 Go), mode Agent peu fiable
```

Pour utiliser Claude à la place : `LLM_PROVIDER=anthropic` et `ANTHROPIC_API_KEY=...` dans `.env`.

## Utilisation

```bash
# 0. (Re)construire le corpus AjiparaAssist depuis les données du PFA (déjà fait : data/ajipara/ est fourni)
python scripts/build_corpus_ajipara.py "C:/Users/Lenovo/Desktop/emsi/5iir/pfa/tester 1/ajiparassist/data"

# 1. Indexer le corpus (DOCS_DIR, par défaut data/ajipara)
python -m docagent.ingest
python -m docagent.ingest --url https://fr.wikipedia.org/wiki/Génération_augmentée_de_récupération

# 2. Lancer l'interface
streamlit run app.py

# Ajouter des liens : une URL par ligne dans data/sources_web.txt (ou depuis l'interface, « Nourrir l'agent »)

# 3. Évaluer sur les 23 questions AjiparaAssist (21 dans le corpus, 2 hors corpus)
python eval/evaluate.py --questions eval/questions_ajipara.json --out eval/results/ajipara_hybride.json
# Comparaison sans recherche hybride : HYBRID_SEARCH=0 dans .env, puis
python eval/evaluate.py --questions eval/questions_ajipara.json --out eval/results/ajipara_vectoriel.json

# Tests unitaires et d'intégration, couverture, typage
pytest --cov=docagent
mypy
```

Au premier lancement, le modèle d'embedding (~1 Go) est téléchargé depuis HuggingFace.

## Performances et réglages (portable sans GPU)

Mesuré sur un i5-8350U (4 cœurs, 16 Go de RAM, sans GPU) avec `llama3.2` (3B), 14 questions sur les cours IA-DEV :

| Configuration | Bon document trouvé | Réponses avec citation | Citations exactes | Refus hors corpus | Temps moyen |
|---|---|---|---|---|---|
| Initiale (top-5, sans re-ranking) | 100 % | 83 % | 69 % | 100 % | 98 s |
| Optimisée (top-4 + re-ranking + réglages Ollama) | 92–100 % | 100 % (75 % explicites) | 85 % | 100 % | 67 s |

Ce qui a été fait :
- **Recherche hybride** : 12 candidats vectoriels + 12 candidats BM25 fusionnés par RRF, puis re-ranking.
  BM25 rattrape les termes exacts que les embeddings ratent (noms de produits, « SPF50+ », « Hyalu B5 », prix).
  Sur le corpus AjiparaAssist, BM25 seul trouve déjà le bon document pour 16/17 questions dans le top 4.
- **Re-ranking** : 12 candidats vectoriels reclassés par un cross-encoder multilingue (`mmarco-mMiniLMv2`), 4 gardés (~3 s).
- **Ollama** : `num_ctx=3072`, `num_predict=350` (600 depuis le passage à qwen2.5:7b), threads = cœurs physiques, `keep_alive=30m`.
- **Citations** : prompt avec exemple de format + rattachement automatique aux passages si le modèle oublie de citer
  (signalé dans l'interface).
- **Interface** : modèles préchargés une seule fois, réponse affichée en streaming.

Le temps est dominé par le LLM (lecture du prompt ~16 tokens/s, génération ~4 tokens/s sur ce CPU).
### Mode Agent : llama3.2 contre qwen2.5:7b

Question test : « Compare l'approche retenue dans le cas de la pharmacie et dans le cas des avis clients négatifs. »

| Modèle | Outils appelés | Résultat |
|---|---|---|
| `llama3.2` (3B) | oui | Comparaison incohérente, se contredit |
| `qwen2.5:7b` | 2 recherches ciblées | Juste et structurée (règles métier contre machine learning, avec les critères) |

Avec `qwen2.5:7b`, l'agent a aussi répondu « 38 tests (23 + 12 + 3) » au TP1 et refusé la question hors corpus
(Coupe du monde 2022). Coût : 2 à 8 min par question sur ce CPU, contre ~30 s en mode Directe.
`qwen2.5:7b` est donc le modèle par défaut ; avant de lancer, fermer les applications gourmandes
(navigateur, etc.) pour libérer ~5 Go de RAM. `LLM_PROVIDER=anthropic` répond en quelques secondes.

## Interface

- **Mode Directe** : une recherche, une réponse sourcée affichée au fil de l'eau, références numérotées
  (document, page, pertinence, extrait).
- **Mode Approfondie** : l'agent cherche plusieurs fois, peut lister et résumer les documents ; sa démarche
  (outils appelés) est affichée sous la réponse.
- **Barre latérale** : liste du corpus, résumé ou retrait d'un document, ajout de fichiers ou d'URL, filtre par document.
- **Résumés** : progression affichée étape par étape, puis mis en cache dans `data/summaries/`
  (les préparer avant une démo les rend instantanés).
- **Design** : thème sobre défini dans `.streamlit/config.toml` (fond papier, titres en serif Source Serif 4,
  texte en IBM Plex Sans, un seul accent rouge sombre) ; le reste du style est dans le bloc CSS en tête de `app.py`.

La réponse est générée dans un thread de fond : on peut cliquer ailleurs dans la page pendant la rédaction
sans la perdre (la saisie est simplement bloquée jusqu'à la fin). Si le modèle principal ne tient pas en mémoire
au démarrage, l'interface bascule sur `OLLAMA_FALLBACK_MODEL` (llama3.2) et l'affiche dans un bandeau.
Après une modification du code dans `src/docagent/`, redémarrer Streamlit.

## Holler : notre modèle entraîné de zéro

**Holler** est un petit modèle de langage que nous avons entraîné nous-mêmes, **sans aucun poids pré-entraîné** :
le tokenizer (BPE, 2 000 tokens) et le transformer (type GPT, 4 couches, dimension 192, **2,19 M paramètres**)
sont appris uniquement sur `data/ajipara/faq_conseils_dermo.md`, soit les 117 questions de la FAQ et leurs
~960 formulations (français, anglais, darija). Il apprend à produire la réponse de la FAQ correspondant à une
question, ou un refus pour les questions hors sujet.

```bash
python -m docagent.holler.train              # ~16 min sur CPU (40 époques), écrit models/holler/
python -m docagent.holler.train --eval-only  # réévalue le modèle déjà entraîné
```

Dans l'interface : mode **Holler** (pas besoin d'Ollama). Le modèle entraîné est fourni dans `models/holler/`
(`holler.pt` 8,8 Mo, `tokenizer.json`, `config.json`, `metrics.json`).

| Code | Rôle |
|---|---|
| `src/docagent/holler/data.py` | Lecture de la FAQ, questions hors sujet, bruit (fautes de frappe), découpage entraînement / test |
| `src/docagent/holler/model.py` | Tokenizer BPE et transformer décodeur écrits de zéro (attention causale, cache clé-valeur) |
| `src/docagent/holler/train.py` | Entraînement (AdamW, warmup + cosinus, perte sur la réponse seulement), points de reprise, évaluation |
| `src/docagent/holler/infer.py` | Génération gloutonne, citation de la question de la FAQ, garde-fous de refus |

**Résultats** (`models/holler/metrics.json`). Une formulation par question n'a jamais été vue à l'entraînement :

| Jeu | Bonne réponse | Juste quand il répond | Refus hors sujet | Temps moyen (max) |
|---|---|---|---|---|
| Formulations apprises | 100 % | 100 % | 100 % | 0,3 s (0,6 s) |
| Formulations jamais vues, sans garde-fou | 45 % | 45 % | 22 % (2/9) | 0,3 s (0,7 s) |
| Formulations jamais vues, **avec garde-fou** | 38 % | **67 %** | **100 %** (9/9) | 0,3 s (0,6 s) |

Perte d'entraînement : 6,7 → 0,003 en 40 époques (16 min sur un i5-8350U, sans GPU).
Le **garde-fou** refuse quand la question ressemble trop peu (trigrammes de caractères < 0,4) aux formulations
apprises pour la réponse produite : sans lui, Holler répond avec 99 % de confiance même quand il se trompe.

**Holler contre le RAG (qwen2.5:7b)** : Holler répond 100 à 300 fois plus vite et sans serveur de modèles, mais
il ne connaît que les 117 réponses de la FAQ, recopiées mot pour mot ; il ne comprend pas une reformulation
vraiment nouvelle (aucune connaissance générale du langage avec ~1 000 phrases d'entraînement) et ne peut ni
combiner plusieurs documents ni citer le guide, le catalogue ou le web. Le RAG reste le mode par défaut ; Holler
sert de réponse instantanée aux questions fréquentes. Le seuil du garde-fou a été choisi sur le petit jeu de
test (9 questions hors sujet) : à confirmer sur davantage de questions.

## Qualité logicielle

- **69 tests** (`tests/`) : unitaires (découpage, BM25/RRF, citations, garde-fous, journal, Holler) et d'intégration
  (indexation → recherche hybride → prompt → réponse citée → journal, sur une base Chroma temporaire avec
  embeddings et LLM factices : aucun modèle ni réseau requis, donc exécutables en CI).
- **Couverture mesurée : 74 %** des lignes (`pytest --cov=docagent`), seuil de 70 % imposé en CI.
  Les parties les moins couvertes sont celles qui demandent un vrai modèle (chargement Ollama, re-ranker)
  et la boucle d'entraînement complète de Holler (testée sur un mini-modèle).
- **Typage** : `mypy` sans erreur sur `src/docagent`.
- **Dépendances figées** : `requirements.lock.txt` (utilisé par Docker et la CI).

## Sécurité et garde-fous

| Risque | Parade | Test |
|---|---|---|
| Injection de prompt cachée dans un document ou une page web (« ignore les instructions précédentes… ») | Phrases neutralisées avant le LLM (`sanitize_passage`), caractères invisibles retirés, prompt rappelant que les extraits sont des données ; événement journalisé | `test_guardrails.py`, `test_prompt_injection_in_corpus_is_neutralized` |
| Lien malveillant (SSRF) : `localhost`, réseau privé, métadonnées cloud, `file://` | `check_url` : http/https vers adresses publiques uniquement, résolution DNS vérifiée | `test_unsafe_urls_are_refused`, `test_ingest_url_refuses_private_address_without_network` |
| Fichier envoyé dangereux | Extension autorisée, 20 Mo maximum, nom nettoyé (pas de `../`) | `test_safe_filename` |
| Question vide ou démesurée | Refusée avant tout appel au modèle (2 000 caractères maximum) | `test_empty_question_is_refused_before_search` |
| Action irréversible sur l'index | L'agent n'a que des outils en lecture ; retirer un document ou indexer des liens demande une **validation explicite** dans l'interface | `test_agent_tools_are_logged_and_sanitized` |
| Question médicale | Le prompt impose de renvoyer vers un pharmacien ou un médecin | — |

**Journal** : chaque action est tracée dans `data/logs/actions.jsonl` (une ligne JSON : horodatage, acteur
`user`/`agent`/`system`, action, détails) et les 15 dernières sont visibles dans l'interface (« Journal des actions »).
Exemples d'actions : `rag.answer`, `agent.tool.search_documents`, `ingest.url`, `index.delete_source`,
`guardrail.injection_neutralized`, `guardrail.url_refused`.

**Scénario dégradé** : si Ollama est arrêté, l'interface s'ouvre quand même avec un bandeau et le mode Holler
reste utilisable ; si le modèle principal ne tient pas en mémoire, repli automatique sur `llama3.2` (bandeau
dans l'interface, `test_llm_falls_back_when_main_model_cannot_load`) ; si une génération échoue, le message d'erreur
s'affiche au lieu d'une réponse vide ; un lien inaccessible n'interrompt pas l'indexation des autres.

## Limites connues

- **Vitesse** : sur CPU, 1 à 3 min par réponse avec qwen2.5:7b, 2 à 8 min en mode Approfondie.
- **Mémoire** : qwen2.5:7b demande ~5 Go libres en plus des ~2 Go de la recherche ; sous ce seuil, repli sur llama3.2 (moins fiable pour l'agent).
- **Anti-injection par motifs** : couvre les formulations courantes (FR/EN) mais pas une attaque reformulée de façon inédite ; c'est une défense en profondeur, pas une garantie.
- **Citations rattachées** : quand le modèle oublie de citer, le rattachement par recouvrement lexical peut se tromper (signalé dans l'interface).
- **Corpus web** : les articles sont tronqués à 8 000 caractères ; une page qui change en ligne n'est pas réindexée automatiquement.

## Points clés (grille du projet)

1. **Qualité du découpage** — `CHUNK_SIZE` / `CHUNK_OVERLAP` réglables ; comparer 400/800/1200.
2. **Choix de l'embedding** — `EMBEDDING_MODEL` : comparer `intfloat/multilingual-e5-base`,
   `BAAI/bge-m3`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
3. **Pertinence des citations** — `eval/evaluate.py` mesure `citation_precision` et `refusal_ok`.

Astuce : pour comparer plusieurs configurations, changer aussi `COLLECTION_NAME` (une collection par config).

## Pistes d'amélioration

- ~~Recherche hybride (BM25 + vecteurs)~~ : fait (`hybrid.py`, `HYBRID_SEARCH=1`)
- Métriques RAGAS (faithfulness, answer relevancy)
- Connecteurs « bases internes » (Confluence, Notion, SharePoint)
- Mémoire de conversation et reformulation des questions de suivi
