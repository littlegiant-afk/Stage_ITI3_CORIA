# Pipeline optique CORIA — Reconstruction 3D d'une goutte pendante

Reconstruction du jumeau numérique d'un banc de mesure optique : deux caméras fixes en
stéréovision à base étroite, un disque lumineux en contre-jour, une aiguille et une goutte
d'eau pendante. Le pipeline calibre les caméras, triangule la position des éléments de la
scène, reconstruit la forme 3D de la goutte à partir d'une seule photo (silhouette
rétroéclairée + ajustement physique de l'équation de Young-Laplace), puis rend la scène
reconstruite avec Mitsuba pour la comparer à la photo réelle.

## Sommaire

- [Installation](#installation)
- [Structure du projet](#structure-du-projet)
- [Conventions de fichiers](#conventions-de-fichiers)
- [Pipeline complet, dans l'ordre](#pipeline-complet-dans-lordre)
- [Référence des commandes](#référence-des-commandes)
- [Notes physiques](#notes-physiques)
- [Limitations connues](#limitations-connues)

## Installation

```bash
pip install opencv-python numpy scipy rawpy matplotlib scikit-image mitsuba drjit
```

Le rendu utilise la variante Mitsuba `llvm_ad_rgb` (CPU, différentiable — nécessaire pour
`-i`). Les photos sont lues au format RAW Canon (`.CR2`) via `rawpy`.

## Structure du projet

```
main.py                    point d'entrée CLI
core/
  calibration.py           calibration caméra (intrinsèques + pose, par vue)
  triangulation.py         triangulation 3D (disque, aiguille, orchestration goutte)
  goutte.py                reconstruction 2D->3D de la goutte, ajustement Young-Laplace
  scene.py                 construction de la scène Mitsuba, rendu forward
  alignement.py            comparaison rendu / photo réelle (IoU, distance de Chamfer)
  optmisation.py           affinage par descente de gradient (rendu différentiable)
  jumelle.py                projection d'un repère 3D sur une photo (contrôle visuel)
  outil.py                  lecture RAW, redimensionnement, utilitaires
constantes/
  constantes.py             paramètres globaux (rendu, optique, résolution)
donnees_calibration/
  donnees.json               positions 3D réelles (mm) des photos de calibration
  calibration_res.json       résultat de calibration + triangulation (généré)
goutte.ply                   maillage de la goutte reconstruite (généré)
```

## Conventions de fichiers

- **Photos** : `.CR2` nommées `DB0A````NNNN````.CR2` (numéro à 4 chiffres), dans le dossier
  source (`-s`, par défaut `./donnees`).
- **`donnees.json`** : positions réelles (mm) associées à chaque photo de calibration,
  organisées par vue (`"A"`, `"B"`) :
  ```json
  { "A": { "DB0A0001.CR2": { "X_mm": 0.0, "Y_mm": 0.0, "Z_mm": 0.0 }, ... },
    "B": { "DB0A0023.CR2": { ... }, ... } }
  ```
- **`calibration_res.json`** : résultat cumulatif de la calibration et des triangulations
  successives (matrices caméra par vue, position 3D du disque et de l'aiguille, diamètres
  physiques). `-t` (triangulation) charge le fichier existant et y fusionne ses résultats,
  sans écraser le reste. **`-c` (calibration), en revanche, réécrit le fichier en entier** —
  toujours l'exécuter avant `-t`, jamais après, sous peine d'effacer les triangulations déjà
  enregistrées.
- **`Le nom de fichier JSON par défaut de `-js` ne correspond à aucun fichier réellement
  écrit par le pipeline** — voir [Notes sur `-js`](#-js--fichier-json).

## Pipeline complet, dans l'ordre

### 1. Prendre les photos de calibration

Déplacer l'aiguille sur une grille de positions 3D connues (typiquement un pas de 5mm sur
X/Y/Z) et photographier chaque position avec les deux caméras (vues A et B). Plus l'écart
angulaire couvert est large (viser plusieurs degrés, pas quelques dixièmes de degré), mieux
la calibration est conditionnée.

### 2. Enregistrer les positions réelles de chaque photo

```bash
python main.py -aj
```
Invite interactive : vue (A/B), numéro d'image, position réelle X/Y/Z en mm. À répéter pour
chaque photo de calibration. Écrit dans `./donnees_calibration/donnees.json`.

### 3. Calibrer les caméras

```bash
python main.py -c -s ./donnees -d ./donnees_calibration
```
Détecte la pointe de l'aiguille sur chaque photo listée dans `donnees.json`, calibre les
deux caméras avec une focale commune, écrit `./donnees_calibration/calibration_res.json`.

**`-d` doit pointer vers le même dossier que `donnees.json`** (`./donnees_calibration`),
sinon la commande ne trouvera pas les positions enregistrées à l'étape 2.

### 4. Trianguler le disque lumineux et l'aiguille

```bash
python main.py -t -s ./donnees -js ./donnees_calibration/calibration_res.json
```
Menu interactif (1: disque, 2: aiguille, 3: goutte — voir étape 5). Faire **1 puis 2** à ce
stade, chacun demandant les numéros de photo pour les vues A et B. Complète
`calibration_res.json` avec `lumiere_3D`, `aiguille_3D`, `diametre_disque_mm`,
`diametre_aiguille_mm`.

### 5. Photographier et reconstruire la goutte

Une fois l'aiguille triangulée (étape 4, choix 2 obligatoire avant celle-ci), photographier
la goutte pendante (vue A suffit) puis :
```bash
python main.py -t -s ./donnees -js ./donnees_calibration/calibration_res.json
# choix 3, puis numéro de la photo de la goutte
```
Génère `./goutte.ply` (maillage) et affiche diamètre, hauteur, volume et tension de surface
déduite (à comparer à ≈72 mN/m pour de l'eau — un grand écart signale un ajustement mal
résolu, voir [Notes physiques](#notes-physiques)).

### 6. Prévisualiser le rendu forward (optionnel)

```bash
python main.py -p -d ./resultats -js ./donnees_calibration/calibration_res.json
```
Menu (inclure aiguille ? inclure goutte ?). Rend la scène reconstruite et sauvegarde
`./resultats/goutte_rendu_forward.png`. Nécessite `goutte.ply` dans le dossier courant si la
goutte est incluse.

### 7. Vérifier l'alignement avec la photo réelle

```bash
python main.py -a 0045 -s ./donnees -d ./resultats -js ./donnees_calibration/calibration_res.json
```
Compare le rendu à `donnees/DB0A0045.CR2` : score IoU (cible > 0.85) et distance de Chamfer
(cible < 3px). Sauvegarde une figure de contrôle dans `./resultats`.

### 8. (Optionnel) Affiner par descente de gradient

```bash
python main.py -i -s ./donnees -d ./resultats -js ./donnees_calibration/opti.json
```
Affine la position/échelle du disque et/ou de l'aiguille par rendu différentiable, comparé
directement à une photo réelle. Écrit les corrections dans le fichier passé à `-js` — voir
la limite importante ci-dessous avant de s'en servir.

## Référence des commandes

| Commande | Rôle | Interactif |
|---|---|---|
| `-aj` | Ajoute une position 3D connue au `donnees.json` | oui |
| `-c` | Calibre les deux caméras à partir des photos + `donnees.json` | non |
| `-t` | Menu de triangulation (disque / aiguille / goutte) | oui |
| `-p` | Rendu forward de la scène reconstruite | oui |
| `-a NUMERO` | Compare le rendu à la photo `NUMERO` (IoU + Chamfer) | oui |
| `-i` | Affine position/échelle par descente de gradient | oui |
| `-np NUMERO` | Projette un repère 3D (X/Y/Z) sur la photo `NUMERO`, pour contrôle visuel | oui |
| `-j` | Réservé (déclaré mais pas encore implémenté) | — |

Options communes : `-s/--source` (dossier photos, défaut `./donnees`), `-d/--destination`
(dossier de sortie, défaut `./resultats`), `-js/--json` (fichier JSON de calibration).

### `-js` / fichier JSON

**La valeur par défaut de `-js` (`./donnees_calibration/calibration.json`) ne correspond à
aucun fichier réellement écrit par le pipeline** — `-c` et `-t` écrivent dans
`calibration_res.json`. Toujours passer explicitement :
```bash
-js ./donnees_calibration/calibration_res.json
```
pour `-t`, `-p`, `-a`, `-np`. Pour `-i`, ce même argument sert de fichier de sortie pour les
corrections de gradient — voir [Limitations connues](#limitations-connues).

## Notes physiques

La forme de la goutte n'est pas un simple contour de silhouette : le profil mesuré pixel par
pixel est ajusté à l'équation de Young-Laplace (équilibre tension de surface + gravité pour
une interface liquide/air axisymétrique), qui ne dépend que de deux paramètres — le rayon de
courbure à l'apex et le nombre de Bond. Cet ajustement régularise la mesure (moins sensible
à un artefact de réfraction isolé sur une goutte transparente en contre-jour) et permet de
déduire une tension de surface comme indicateur de cohérence physique : un résultat proche
de 72 mN/m (eau à température ambiante) valide la reconstruction.

## Limitations connues

- **`-i` (optimisation par gradient) n'est pas connecté à `-p` ni `-a`** : les corrections de
  position/échelle calculées sont bien écrites dans le JSON passé à `-js`, mais
  `afficher_modelisation_forward` et `pipeline_alignement` n'acceptent pas encore de chemin
  vers ce fichier de corrections dans `main.py`. Les résultats de `-i` ne sont donc pas
  automatiquement pris en compte lors d'un rendu ultérieur.
- **`-j`/`--jumeau`** est déclaré dans les arguments mais n'a pas de comportement associé.
- La question de vue (A/B) posée par `-a` est collectée mais pas encore utilisée pour une
  correction de distorsion (les matrices caméra actuelles n'en portent pas).
- La position triangulée de l'aiguille (`aiguille_3D`) peut diverger de la position réelle
  observée sur une photo donnée (aiguille déplacée entre calibration et prise de vue). `-t`
  (choix 3, goutte) et `-a` corrigent automatiquement ce décalage pour leurs besoins propres ;
  si l'écart est important et récurrent, il vaut mieux retrianguler l'aiguille (étape 4) sur
  des photos plus proches dans le temps de la séance de mesure de la goutte.
