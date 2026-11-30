# TAL : classification de textes financiers, refaite pour pouvoir être vérifiée

[English](README.md)

Ce dépôt est né d'un projet étudiant de traitement automatique du langage pour la finance : analyse de sentiment sur des actualités et des tweets financiers, et reconnaissance d'entités nommées, le tout dans des notebooks Jupyter (avril 2025). Les notebooks sont toujours là, intacts, dans `Notebook/`.

L'ancien README décrivait une application web Flask. Il n'y en a pas dans ce dépôt. Ce qu'il y a : huit notebooks et, maintenant, une petite expérience reproductible sur la partie sentiment. C'est la raison de cette réécriture : en refaisant le traitement des données des notebooks, on voit que leurs chiffres principaux ne veulent pas dire ce qu'ils semblent dire.

## La découverte

Les notebooks de sentiment fusionnent deux jeux de données publics et découpent les lignes au hasard. Les données fusionnées comptent **88 682 lignes mais seulement 32 424 textes distincts** : la collection FinGPT répète ses lignes, et 9 409 des 11 739 tweets distincts du jeu Twitter se trouvent aussi dans FinGPT. Après un découpage aléatoire, **76 % des lignes de test ont une copie exacte dans l'entraînement**. Un modèle qui apprend par cœur obtient un bon score.

Mêmes modèles, mêmes variables, deux protocoles (moyenne sur 3 graines, 20 % de test) :

| Modèle (TF-IDF, 1-2 grammes) | Découpage aléatoire des lignes (comme dans les notebooks) | Dédoublonné, puis découpé |
|---|---|---|
| SVM linéaire | 0,901 exactitude / 0,895 F1 macro | 0,710 / 0,700 |
| Régression logistique | 0,898 / 0,892 | 0,720 / 0,709 |
| Forêt aléatoire | 0,909 / 0,899 | 0,669 / 0,617 |
| Bayes naïf complémentaire | 0,791 / 0,784 | 0,694 / 0,687 |
| *Toujours prédire la classe majoritaire* | non lancé | environ 0,40 (positif = 39,7 % des textes dédoublonnés) |
| Affinage de DistilBERT (`sentiment.finetune`) | non lancé | non mesuré, voir plus bas |

La première colonne reproduit les notebooks (SVM 0,900 et forêt aléatoire 0,911 dans le notebook avec mots vides). La seconde montre ce que les modèles savent faire sur des textes qu'ils n'ont pas vus. La forêt aléatoire perd le plus, ce qui est la signature de l'apprentissage par cœur.

Ce qu'on en tire :

1. Les exactitudes de 0,94 à 0,95 enregistrées dans les notebooks pour FinBERT, BERT et DistilBERT affinés ont été mesurées sur le découpage avec fuite. Je ne les ai pas relancées. Elles sont à lire comme une borne haute, pas comme une performance attendue.
2. Sur les données dédoublonnées, les modèles linéaires simples sont à environ 0,71-0,72 d'exactitude. C'est le chiffre à battre.
3. Retirer les mots vides n'aide pas : cela coûte environ un point aux modèles linéaires et ne change rien à la forêt (tableau complet dans `results/RESULTS.md`). Les deux notebooks d'origine ne peuvent pas le montrer, car ils n'utilisent ni les mêmes données ni les mêmes jeux de test.
4. Tout ceci compare des tweets et des titres annotés par des personnes différentes avec des consignes différentes. Je n'ai pas étudié ce que donne un modèle entraîné sur une source et testé sur l'autre, qui est la question la plus intéressante.

## Reproduire

```bash
make setup        # .venv avec les dépendances figées
make test         # tests unitaires, sans réseau
make baselines    # télécharge les deux jeux de données sur Hugging Face et lance tout (environ une heure sur un CPU de portable, surtout les forêts)
```

`python -m sentiment.run --seeds 0 --models linear_svm` donne une vérification en une minute. Sorties : `results/metrics.json` (chaque exécution) et `results/RESULTS.md` (tableaux).

Affinage d'un transformer, en option :

```bash
pip install -r requirements-transformers.txt
python -m sentiment.finetune --model distilbert-base-uncased --protocol dedup --epochs 2
```

`--protocol random` reprend le découpage des notebooks. Je n'ai **aucun résultat de transformer à présenter**. Le script fonctionne (un test sur 2 000 lignes d'entraînement et 1 000 de test, une époque, sur le GPU Apple, a donné 0,67 d'exactitude, ce qui prouve seulement qu'il tourne), mais une exécution complète de DistilBERT s'est mise à ramper sur mon portable et je l'ai arrêtée. Il faut un vrai GPU. Les chiffres FinBERT, BERT et DistilBERT des notebooks restent donc non vérifiés.

## Construction de l'expérience

```mermaid
flowchart LR
    A[twitter-financial-news-sentiment<br/>11 924 lignes] --> M[fusion, 3 classes]
    B[fingpt-sentiment-train<br/>76 758 lignes] --> M
    M --> N[normalisation du texte<br/>sans liens, mentions, ponctuation]
    N --> R[découpage aléatoire des lignes<br/>comme dans les notebooks]
    N --> D[dédoublonnage<br/>textes aux étiquettes contradictoires retirés]
    D --> S[découpage stratifié 70/10/20]
    R --> T[bases TF-IDF ou affinage]
    S --> T
    T --> E[F1 macro, exactitude, recouvrement test / entraînement]
```

- `sentiment/data.py` : chargement, correspondance des étiquettes, normalisation, dédoublonnage, découpage, mesure du recouvrement.
- `sentiment/baselines.py` : TF-IDF (10 000 variables, 1-2 grammes) avec SVM linéaire, régression logistique, Bayes naïf complémentaire et forêt aléatoire. La régularisation `C` est choisie sur la validation.
- `sentiment/run.py` : l'étude. `sentiment/finetune.py` : affinage optionnel d'un transformer.
- `tests/` : 9 tests sur le code des données (étiquettes, dédoublonnage, proportions, fuite) et sur les modèles avec un problème jouet. La CI les lance.

Sept textes avaient des étiquettes contradictoires entre sources et ont été retirés. Les étiquettes à sept niveaux de FinGPT (légèrement, modérément, fortement) sont ramenées à positif ou négatif.

## Les notebooks

`docs/NOTEBOOKS.md` (en anglais) décrit chaque notebook, les chiffres qu'ils contiennent et les problèmes trouvés : le découpage avec fuite, des variantes « sans mots vides » qui n'utilisent pas les mêmes données, des entraînements RoBERTa qui n'ont rien appris (exactitude égale à la classe majoritaire), une base CRF cassée et une métrique par jeton dans les notebooks NER, et des correspondances d'étiquettes contradictoires dans les démos NER. La partie NER n'est pas reproduite ici ; ses chiffres ne sont pas comparables aux F1 par entité publiés.

`Notebook/Projet_Financial_Analyse_Using_NLP` est un pointeur de sous-module sans fichier `.gitmodules` : il ne pointe vers rien de récupérable.

## Limites

- Une seule expérience, sur un seul couple de jeux de données, avec des modèles classiques seulement (3 graines). Les transformers sont le point faible : aucun résultat mesuré sur des données propres.
- Les modèles classiques ne sont réglés que sur `C`.
- La liste de mots vides est celle de scikit-learn, pas celle de NLTK plus des mots financiers du notebook.
- Les textes sont comparés après normalisation ; les quasi-doublons (un retweet avec un mot changé) ne sont pas détectés, donc les chiffres dédoublonnés peuvent rester un peu optimistes.
- La partie NER est documentée, pas reproduite.

## Licence

L'ancien README annonçait MIT ; il n'y a pas de fichier de licence dans le dépôt. Je n'en ai pas ajouté.
