# Pipeline optique CORIA — Goutte pendante et champ lumineux diffus

Jumeau numérique d'un banc de mesure optique : deux caméras fixes en stéréovision à base
étroite, un disque lumineux en contre-jour, une aiguille et une goutte d'eau pendante.

Le pipeline couvre désormais la chaîne complète du sujet :

1. **Calibration** des caméras et **triangulation** des éléments de la scène ;
2. **Reconstruction 3D de la goutte** à partir d'une seule photo (silhouette
   rétroéclairée + ajustement physique de l'équation de Young-Laplace) ;
3. **Jumeau numérique Mitsuba 3** : rendu forward, vérification d'alignement (IoU,
   Chamfer), rendu inverse différentiable ;
4. **Rétro-tracé des rayons de caustique** : chaque pixel de caustique définit un rayon
   caméra qui, réfracté par la goutte reconstruite, atterrit en un point du fond diffus
   avec une direction d'incidence donnée ;
5. **Analyse du champ lumineux** : test de l'hypothèse « source surfacique uniforme et
   lambertienne », ajustement de modèles de source, export d'une carte de radiance
   utilisable comme émetteur texturé dans la scène jumelle.

## Sommaire

- [Installation](#installation)
- [Structure du projet](#structure-du-projet)
- [Conventions de fichiers](#conventions-de-fichiers)
- [Pipeline complet, dans l'ordre](#pipeline-complet-dans-lordre)
- [Référence des commandes](#référence-des-commandes)
- [Notes physiques et radiométriques](#notes-physiques-et-radiométriques)
- [Limitations connues](#limitations-connues)

## Installation

```bash
pip install opencv-python numpy scipy rawpy matplotlib scikit-image mitsuba drjit
```

Le rendu utilise la variante Mitsuba `llvm_ad_rgb` (CPU, différentiable — nécessaire pour
`-i` et pour le rétro-tracé `-rt`, qui délègue les intersections rayon/goutte à Mitsuba).
Les photos sont lues au format RAW Canon (`.CR2`) via `rawpy`, en deux versions : une
version gamma-encodée pour la détection (contours, silhouettes) et une version **linéaire**
pour toute mesure radiométrique (voir [notes](#notes-physiques-et-radiométriques)).

## Structure du projet

```
main.py                    point d'entrée CLI (voir python main.py -h)
core/
  calibration.py           calibration caméra (intrinsèques + pose, par vue)
  triangulation.py         triangulation 3D (disque, aiguille, orchestration goutte)
                           + figures de contrôle (cercle détecté, pointe + largeur aiguille)
  goutte.py                reconstruction 2D->3D de la goutte, ajustement Young-Laplace
  scene.py                 scène Mitsuba, rendu forward ; émetteur uniforme OU texturé
  alignement.py            comparaison rendu / photo réelle (IoU, distance de Chamfer)
  optmisation.py           rendu inverse : passe 1 géométrie du disque (position+échelle),
                           passe 2 carte de radiance du disque (texture optimisable)
  caustique.py             rétro-tracé des rayons de caustique jusqu'au fond diffus
  champ_lumineux.py        agrégation des rayons, test lambertien/uniforme, modèles de
                           source, export de la carte de radiance (EXR)
  jumelle.py               projection d'un repère 3D sur une photo (contrôle visuel)
  outil.py                 lecture RAW (gamma + linéaire), redimensionnement, utilitaires
  logger.py                affichage console harmonisé ([i]/[✓]/[!]/[x]/[?])
constantes/
  constantes.py            paramètres globaux (rendu, optique, résolution)
donnees_calibration/
  donnees.json             positions 3D réelles (mm) des photos de calibration
  calibration_res.json     résultat de calibration + triangulations (généré)
resultats/
  ply/goutte.ply           maillage de la goutte reconstruite (généré)
  optimisation/opti.json   corrections issues du rendu inverse (généré)
  champ_lumineux/          rayons rétro-tracés (NPZ par photo), analyse du champ,
                           carte de radiance mesurée (généré)
```

## Conventions de fichiers

- **Photos** : `.CR2` nommées `DB0A NNNN .CR2` (numéro à 4 chiffres, sans espaces), dans
  le dossier source (`-s`, par défaut `./donnees`).
- **`donnees.json`** : positions réelles (mm) associées à chaque photo de calibration,
  organisées par vue (`"A"`, `"B"`) :
  ```json
  { "A": { "DB0A0001.CR2": { "X_mm": 0.0, "Y_mm": 0.0, "Z_mm": 0.0 }, ... },
    "B": { "DB0A0023.CR2": { ... }, ... } }
  ```
- **`calibration_res.json`** : résultat cumulatif de la calibration et des triangulations
  successives (matrices caméra par vue, `lumiere_3D`, `aiguille_3D`, diamètres physiques).
  `-t` charge le fichier existant et y fusionne ses résultats, sans écraser le reste.
  **`-c` (calibration), en revanche, réécrit le fichier en entier** — toujours l'exécuter
  avant `-t`, jamais après, sous peine d'effacer les triangulations déjà enregistrées.
- **`opti.json`** : corrections position/échelle par élément (`disque`, `aiguille`,
  `goutte`) et, le cas échéant, chemin de la texture de radiance optimisée
  (`radiance_disque`). Lu automatiquement par `scene_final_config` : les résultats de
  `-i` sont pris en compte par tous les rendus ultérieurs (`-p`, `-a`).
- **`rayons_NNNN.npz`** (un par photo, sous `resultats/champ_lumineux/`) : impacts 3D sur
  le plan du fond, directions incidentes, radiances relatives `L / L_fond`, angles
  d'incidence. Produits par `-rt`, consommés par `-cl`.
- **La valeur par défaut de `-js` (`./donnees_calibration/calibration.json`) ne
  correspond à aucun fichier réellement écrit par le pipeline** — `-c` et `-t` écrivent
  `calibration_res.json`. Toujours passer explicitement
  `-js ./donnees_calibration/calibration_res.json` (voir [référence](#-js--fichier-json)).

## Pipeline complet, dans l'ordre

### 1. Prendre les photos de calibration

Déplacer l'aiguille sur une grille de positions 3D connues (typiquement un pas de 5 mm
sur X/Y/Z) et photographier chaque position avec les deux caméras (vues A et B). Plus
l'écart angulaire couvert est large (viser plusieurs degrés), mieux la calibration est
conditionnée — c'est la principale source d'erreur du banc actuel (base stéréo ≈ 3.6°).

### 2. Enregistrer les positions réelles de chaque photo

```bash
python main.py -aj
```
Invite interactive : vue (A/B), numéro d'image, position réelle X/Y/Z en mm. À répéter
pour chaque photo. Écrit dans `./donnees_calibration/donnees.json`.

### 3. Calibrer les caméras

```bash
python main.py -c -s ./donnees -d ./donnees_calibration
```
Détecte la pointe de l'aiguille sur chaque photo listée dans `donnees.json`, calibre les
deux caméras avec une focale commune, écrit `./donnees_calibration/calibration_res.json`.
**`-d` doit pointer vers le même dossier que `donnees.json`**, sinon la commande ne
trouvera pas les positions enregistrées à l'étape 2.

Contrôle visuel de la pose retrouvée :
```bash
python main.py -np ./donnees -js ./donnees_calibration/calibration_res.json
```

### 4. Trianguler le disque lumineux et l'aiguille

```bash
python main.py -t -s ./donnees -js ./donnees_calibration/calibration_res.json
```
Menu interactif (1 : disque, 2 : aiguille, 3 : goutte — voir étape 5). Faire **1 puis 2**
à ce stade, chacun demandant les numéros de photo pour les vues A et B. Chaque
triangulation affiche une figure de contrôle sur les deux vues : cercle détecté pour le
disque ; pointe retenue (croix rouge) et largeur mesurée (traits verts + cote) pour
l'aiguille. Complète `calibration_res.json` avec `lumiere_3D`, `aiguille_3D`,
`diametre_disque_mm`, `diametre_aiguille_mm`.

### 5. Photographier et reconstruire la goutte

Une fois l'aiguille triangulée (étape 4, choix 2 obligatoire avant celle-ci),
photographier la goutte pendante (vue A suffit) puis :
```bash
python main.py -t -s ./donnees -js ./donnees_calibration/calibration_res.json
# choix 3, puis numéro de la photo de la goutte
```
Génère `./resultats/ply/goutte.ply` et affiche diamètre, hauteur, volume et tension de
surface déduite (à comparer à ≈ 72 mN/m pour de l'eau — un grand écart signale un
ajustement mal résolu, voir [notes](#notes-physiques-et-radiométriques)).

### 6. Prévisualiser le rendu forward (optionnel)

```bash
python main.py -p -d ./resultats -js ./donnees_calibration/calibration_res.json
```
Menu (inclure aiguille ? inclure goutte ?). Rend la scène reconstruite et sauvegarde
`./resultats/goutte_rendu_forward.png`. Si une texture de radiance optimisée existe dans
`opti.json` (étape 8, passe 2), elle est appliquée automatiquement à l'émetteur.

### 7. Vérifier l'alignement avec la photo réelle

```bash
python main.py -a 0045 -s ./donnees -d ./resultats -js ./donnees_calibration/calibration_res.json
```
Compare le rendu à `donnees/DB0A0045.CR2` : score IoU (cible > 0.85) et distance de
Chamfer (cible < 5 px). La position de l'aiguille est recalée automatiquement sur la
photo (`corriger_position_aiguille_3D`). Sauvegarde une figure de contrôle dans
`./resultats`.

### 8. (Optionnel) Rendu inverse

```bash
python main.py -i -s ./donnees -d ./resultats -js ./donnees_calibration/calibration_res.json
```
- **Passe 1 — géométrie** : échelle (et optionnellement position) du disque lumineux par
  descente de gradient, contre un masque binaire extrait d'une photo sans aiguille.
- **Passe 2 — radiance** (proposée à la suite) : carte de radiance du disque (texture
  64×64) optimisée contre la photo réelle **linéaire**. Écrit la texture EXR et la
  référence dans `opti.json` — les rendus suivants l'utilisent automatiquement.

### 9. Rétro-tracer les caustiques

Photographier une **série de gouttes de formes et positions variées** (le système de
translation multi-axes sert à élargir l'échantillonnage angulaire du champ), reconstruire
la goutte correspondante (étape 5), puis :
```bash
python main.py -rt -s ./donnees -d ./resultats -js ./donnees_calibration/calibration_res.json
# numéro(s) de photo, ex : 0043 ou 0043,0044,0045
```
Pour chaque photo : détection des pixels de caustique (zones claires à l'intérieur de la
silhouette, seuil relatif au fond), génération des rayons caméra, réfraction air→eau puis
eau→air sur le maillage reconstruit (les réflexions totales internes sont écartées et
comptées), propagation jusqu'au plan du disque. Sortie : un NPZ de rayons par photo et une
figure de contrôle (pixels détectés + carte des impacts sur le disque). **Vérifier sur la
figure que les pixels rouges couvrent la caustique centrale et non la pénombre du bord** ;
sinon, ajuster `SEUIL_CAUSTIQUE_RELATIF` dans `core/caustique.py`.

### 10. Analyser le champ lumineux

```bash
python main.py -cl -d ./resultats -js ./donnees_calibration/calibration_res.json
```
Agrège tous les `rayons_*.npz`, puis :
- **Test lambertien** : radiance L en fonction de l'angle d'incidence θ, ajustements
  concurrents L = L₀ (lambertien) et L = L₀·cosᵐθ (lobe). Verdict si la variation de
  L(θ) reste < 10 % et |m| < 0.5.
- **Test d'uniformité** : L en fonction de la position radiale r sur le disque,
  ajustement L = L₀(1 + a₂r² + a₄r⁴) (vignettage).
- **Export** (optionnel) de la carte de radiance mesurée en EXR, directement utilisable
  comme texture d'émetteur — à confronter à la carte issue de la passe 2 du rendu
  inverse : la concordance de ces deux méthodes indépendantes est un résultat en soi.

Résultats : `resultats/champ_lumineux/analyse_champ_lumineux.png`, `champ_lumineux.json`,
`radiance_disque.exr/.png`.

## Référence des commandes

`python main.py -h` affiche l'aide complète, groupée, avec l'ordre conseillé.

| Commande | Rôle | Interactif |
|---|---|---|
| `-aj` | Ajoute une position 3D connue à `donnees.json` | oui |
| `-c` | Calibre les deux caméras à partir des photos + `donnees.json` | non |
| `-np DOSSIER` | Projette un repère 3D (X/Y/Z) sur une photo, contrôle visuel | oui |
| `-t` | Menu de triangulation (disque / aiguille / goutte) | oui |
| `-g` | Reconstruction de la goutte (silhouette + Young-Laplace, export PLY) | oui |
| `-p` | Rendu forward de la scène reconstruite | oui |
| `-a NUMERO` | Compare le rendu à la photo `NUMERO` (IoU + Chamfer) | oui |
| `-i` | Rendu inverse : géométrie du disque, puis carte de radiance | oui |
| `-rt` | Rétro-trace les rayons de caustique jusqu'au fond diffus | oui |
| `-cl` | Analyse du champ lumineux (test lambertien, modèles, texture) | oui |

Les commandes sont mutuellement exclusives : une seule par lancement.

Options communes : `-s/--source` (dossier photos, défaut `./donnees`),
`-d/--destination` (dossier de sortie, défaut `./resultats`), `-js/--json` (fichier JSON
de calibration).

### `-js` / fichier JSON

**La valeur par défaut de `-js` (`./donnees_calibration/calibration.json`) ne correspond
à aucun fichier réellement écrit par le pipeline** — `-c` et `-t` écrivent dans
`calibration_res.json`. Toujours passer explicitement :
```bash
-js ./donnees_calibration/calibration_res.json
```
pour `-t`, `-g`, `-p`, `-a`, `-np`, `-i`, `-rt` et `-cl`. Les corrections du rendu
inverse, elles, vont dans `./resultats/optimisation/opti.json` (chemin fixe, lu
automatiquement).

## Notes physiques et radiométriques

**Forme de la goutte.** Le profil mesuré pixel par pixel est ajusté à l'équation de
Young-Laplace (équilibre tension de surface + gravité pour une interface liquide/air
axisymétrique), qui ne dépend que de deux paramètres — rayon de courbure à l'apex et
nombre de Bond. Cet ajustement régularise la mesure (moins sensible à un artefact de
réfraction isolé sur une goutte transparente en contre-jour) et fournit une tension de
surface comme indicateur de cohérence : un résultat proche de 72 mN/m (eau à température
ambiante) valide la reconstruction.

**Gamma vs linéaire.** `obtenir_image` (rawpy par défaut) applique une courbe gamma :
adaptée à l'affichage et à la détection de contours, **pas** aux mesures de radiance.
`obtenir_image_lineaire` (gamma 1.0, pas d'auto-exposition, 16 bits) fournit des valeurs
proportionnelles au flux capté. Règle du projet : **détection sur l'image gamma, mesure
sur l'image linéaire** (les deux étant pixel-alignées, issues du même RAW). C'est ce que
font `-rt` (radiance des caustiques) et la passe 2 de `-i` (comparaison au rendu Mitsuba,
lui-même linéaire).

**Radiances relatives.** Toutes les radiances du champ lumineux sont normalisées par la
radiance médiane du fond hors silhouette (`L / L_fond`), mesurée sur chaque photo : les
résultats sont comparables entre clichés sans calibration radiométrique absolue.

**Rétro-tracé.** Les intersections rayon/goutte sont déléguées à Mitsuba
(`scene.ray_intersect`) sur une scène contenant uniquement le maillage PLY, positionné
exactement comme dans le rendu (mêmes corrections `opti.json` + recalage par photo). La
géométrie tracée est donc strictement identique à la géométrie rendue. Seule la caustique
primaire est considérée (deux réfractions) ; les rayons en réflexion totale interne sont
écartés et comptés.

## Limitations connues

- **Conditionnement de la calibration** : la base stéréo étroite (≈ 3.6°) limite la
  précision en profondeur, qui se propage en incertitude angulaire sur le champ lumineux
  reconstruit. Élargir le balayage latéral des positions de calibration est le levier
  principal.
- **Distorsion** : les matrices caméra ne portent pas de distorsion mesurée
  (`CALIB_FIX_K1/K2/K3`) ; la question de vue (A/B) posée par `-a` est collectée mais pas
  encore exploitée pour une correction.
- **Recalage de l'aiguille** : la position triangulée (`aiguille_3D`) peut diverger de la
  position observée sur une photo donnée (aiguille déplacée entre calibration et prise de
  vue). `-t` (choix 3), `-a` et `-rt` la recalent automatiquement (correction au premier
  ordre en X) ; si l'écart est important et récurrent, retrianguler l'aiguille sur des
  photos plus proches dans le temps de la séance de mesure.
- **Champ lumineux : couverture angulaire**. Une seule goutte n'échantillonne qu'une
  plage étroite d'angles d'incidence ; le verdict lambertien de `-cl` n'est fiable
  qu'avec plusieurs photos de gouttes de formes/positions variées. Le module avertit
  explicitement si la plage est trop étroite pour conclure.
- **Passe radiance de `-i`** : la clé du paramètre de texture est recherchée par motif
  dans le graphe Mitsuba (`disque…radiance…data`) ; selon la version de Mitsuba, le nom
  peut différer — `print(mi.traverse(scene))` donne le nom exact le cas échéant.
