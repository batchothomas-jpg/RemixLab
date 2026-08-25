# RemixLab

Un atelier de remix qui tourne sur ta machine. Tu importes une instrumentale,
l'outil la lit (tempo, mesures, tonalité, structure), puis tu la réarranges, tu
changes son style, tu sépares ses stems, ou tu la fais re-jouer par un modèle
génératif.

Pas de compte, pas d'abonnement, pas de crédits, pas d'upload : les fichiers ne
quittent pas ton disque.

---

## Ce que ça fait

**Analyser** — tempo, grille de mesures, tonalité, et un découpage en sections
étiquetées `A`, `B`, `C`. Les sections qui se ressemblent portent la même
lettre : les deux refrains d'un morceau sortent tous les deux en `B`.

**Réarranger** — tu écris la structure voulue et l'outil recompose le morceau,
en coupant toujours sur un début de mesure.

```
A A B A          structure pop classique
B x4             on ne garde que le refrain, bouclé
0-8 x2 32-40     des plages de mesures explicites
A B A B B A      version longue
```

Le tempo et la tonalité se changent au passage, sans toucher l'un quand tu
modifies l'autre.

**Changer le style** — douze presets qui appliquent d'un coup un tempo, un
groove et une chaîne d'effets : boom bap, lo-fi, trap, drill, house, techno,
drum & bass, afrobeats, synthwave, cinématique, phonk. Instantané, aucun GPU
nécessaire. Tous les réglages sont aussi accessibles à la main.

**Séparer les stems** — batterie, basse, voix, harmonie, via Demucs. Tu peux
ensuite les redoser, en couper un, ou n'en régénérer qu'un seul.

**Remix génératif** — le modèle ACE-Step réécoute ton instru et la re-joue dans
le style que tu décris. Un curseur règle la fidélité à l'original : rester très
proche et ne changer que la couleur, ou laisser le modèle réinterpréter
librement.

---

## Installation

Il faut **Python 3.10 ou plus récent**. Si tu ne l'as pas :
[python.org](https://www.python.org/downloads/windows/) — coche bien
« Add Python to PATH » pendant l'installation.

```
install.bat
```

Cinq minutes environ. Ensuite :

```
run.bat
```

L'interface s'ouvre sur <http://127.0.0.1:7860>.

**ffmpeg** est utile mais optionnel : sans lui, les `.wav`, `.flac`, `.mp3` et
`.ogg` fonctionnent, mais pas les `.m4a` ni l'export mp3. Pour l'ajouter :

```
winget install Gyan.FFmpeg
```

### Les deux modules optionnels

```
install_stems.bat     séparation en batterie / basse / voix / harmonie
install_remix.bat     remix génératif en local
```

Chacun installe PyTorch (~2,5 Go). Tu peux très bien t'en passer : l'analyse,
le réarrangement et les effets n'en ont pas besoin.

---

## Ta configuration : Windows + Radeon RX 7000

C'est le point qui demande une explication, parce que le monde de l'IA est
écrit pour NVIDIA et que ça change ce que ta machine peut faire.

| Fonction | Sur ton PC | Vitesse |
|---|---|---|
| Analyse | CPU | 5-10 s par morceau |
| Réarrangement, tempo, tonalité | CPU | quelques secondes |
| Effets et presets | CPU | quasi instantané |
| Séparation de stems | CPU (DirectML tenté, retombe dessus automatiquement) | ~1 min par minute d'audio |
| **Remix génératif** | **CPU seulement** | **5-15 min par minute d'audio** |

Les trois premières lignes ne posent aucun problème : c'est du traitement du
signal, ton processeur les fait sans effort.

Les deux dernières tournent en pratique sur CPU. Pour les stems, RemixLab
essaie d'abord DirectML, mais htdemucs (le modèle par défaut) utilise en
interne une FFT qui produit des nombres complexes, un type que DirectML ne
sait pas traiter — l'essai est isolé dans un sous-processus, qui s'arrête
proprement dès que l'opérateur manque, et RemixLab refait alors le calcul sur
CPU sans rien te demander. Rien à faire de ton côté : `python cli.py stems`
fonctionne, juste sans accélération GPU sur cette carte.

Le remix génératif est le seul vrai obstacle. ACE-Step ne sait parler qu'à
CUDA (NVIDIA), à Metal (Apple) ou au processeur. DirectML, la couche qui
permet d'utiliser une Radeon sous Windows, ne couvre pas tous les opérateurs
dont un modèle de diffusion a besoin — et contrairement à Demucs, il n'y a
pas de repli automatique possible : le calcul se fait entièrement sur CPU
(ou sur Colab, voir plus bas).

**Deux solutions, et la seconde est de loin la plus confortable :**

1. **En local sur le CPU** — ça marche, c'est juste lent. Pour un extrait de
   30 à 60 secondes, compte 5 à 10 minutes. Utilisable si tu lances un rendu et
   que tu vas faire autre chose.

2. **Sur le GPU gratuit de Google Colab** — ouvre
   [`colab/remixlab_gpu.ipynb`](colab/remixlab_gpu.ipynb) sur
   [colab.research.google.com](https://colab.research.google.com), envoie ton
   fichier, récupère le remix. Quelques secondes de calcul, et le niveau
   gratuit donne largement de quoi travailler. Le fichier revient ensuite dans
   RemixLab en local pour le réarrangement et le mixage.

**Et si tu changes de carte un jour :** AMD publie depuis 2025 des versions
officielles de PyTorch pour Windows, mais réservées aux Radeon RX 9070 /
9070 XT / 9060 XT, RX 7900 XTX, Radeon PRO W7900 et Ryzen AI. Sur ces
cartes-là, tout fonctionne comme sur NVIDIA — RemixLab le détecte tout seul.
Voir la [documentation ROCm on Radeon](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/).

Pour savoir ce que ta machine propose :

```
python cli.py hardware
```

---

## En ligne de commande

L'interface web couvre tout, mais la ligne de commande est plus rapide pour
traiter plusieurs fichiers.

```bat
python cli.py info      instru.wav
python cli.py info      instru.wav --section-bars 4 --json analyse.json

python cli.py style     instru.wav --preset boom_bap --plan
python cli.py style     instru.wav --preset lofi --key "F min"

python cli.py plan      instru.wav "A A B A" --bpm 90
python cli.py plan      instru.wav "B x4" -o boucle.wav

python cli.py stems     instru.wav --device auto
python cli.py generate  instru.wav --preset trap --strength 0.5

python cli.py hardware
```

---

## Depuis Python

Les modules s'utilisent aussi directement, par exemple pour traiter un dossier
entier.

```python
from remixlab import load, save, analyze, apply_preset, rearrange, retempo
from remixlab import fx

audio = load("instru.wav")
info = analyze(audio)
print(info.summary())

# 1. Un preset complet
out, log = apply_preset(audio, info, "boom_bap", use_plan=True)
save(out, "boom_bap.wav")

# 2. Ou pas à pas
out = rearrange(audio, info, "A A B A B")
out = retempo(out, info.tempo, 88)
out = fx.saturate(out, drive_db=6)
out = fx.reverb(out, seconds=1.8, mix=0.2)
out = fx.limiter(out)
save(out, "ma_version.wav")

# 3. Les stems
from remixlab.separate import separate
stems = separate("instru.wav")
save(stems.instrumental(), "sans_voix.wav")
save(stems.remix({"drums": +2, "bass": 0, "other": -4, "vocals": -60}), "mix.wav")
```

---

## Comment c'est fait

```
remixlab/
  audio_io.py    chargement, sauvegarde, fondus, assemblage
  analyze.py     tempo, downbeats, tonalité, sections
  rearrange.py   découpe, plans, tempo, transposition, swing
  fx.py          filtres, saturation, bitcrush, pompage, réverbération
  presets.py     les douze styles, sous forme de données
  separate.py    Demucs
  remix.py       ACE-Step
  device.py      détection CUDA / ROCm / DirectML / CPU
app.py           interface web (Gradio)
cli.py           ligne de commande
colab/           notebook GPU gratuit
```

Les couches sont indépendantes : `analyze`, `rearrange`, `fx` et `presets` ne
dépendent que de numpy, scipy et librosa. `separate` et `remix` s'importent
seulement quand tu les utilises — si PyTorch n'est pas installé, le reste
fonctionne quand même.

**Quelques choix d'implémentation qui expliquent le résultat :**

Les coupes sont toujours ramenées sur un début de mesure. Le repérage des
downbeats compare l'énergie d'attaque des quatre positions possibles dans la
mesure et retient la plus forte — c'est simple, et fiable sur de la musique à
batterie marquée.

L'étiquetage des sections passe par un regroupement hiérarchique de descripteurs
timbraux (MFCC) et harmoniques (chroma) calculés temps par temps. C'est ce qui
permet de reconnaître qu'un refrain est déjà passé.

Le swing découpe chaque temps en deux croches, allonge la première et raccourcit
la seconde d'autant. Les fragments sont recollés au sample près, sans crossfade,
sinon les quelques millisecondes perdues à chaque jonction feraient dériver le
tempo sur la longueur du morceau.

Si [Rubber Band](https://breakfastquay.com/rubberband/) est installé et
accessible dans le PATH, il est utilisé pour l'étirement temporel et la
transposition — la qualité sur les transitoires est nettement meilleure que le
vocodeur de phase de librosa, qui sert de solution de repli.

---

## Limites, dites honnêtement

Le réarrangement est très fiable sur de la musique à grille régulière : hip-hop,
house, pop, électro. Sur du jazz rubato, du classique ou tout ce qui n'a pas de
tempo stable, la détection de mesures se perd et les coupes tombent mal.

L'étirement temporel commence à s'entendre au-delà de ±25 %. Pour passer de 90 à
174 BPM, mieux vaut viser le double exact (90 → 180) puis ajuster, ou accepter
la texture.

La détection de tonalité se trompe régulièrement entre une tonalité majeure et
sa relative mineure — elles partagent les mêmes notes. Le pourcentage de
confiance affiché indique à quel point le second candidat était proche.

Le remix génératif produit un résultat par tirage : deux essais avec le même
prompt donnent deux morceaux différents. C'est normal, et c'est pour ça que le
paramètre de graine existe.

---

## Ce que ça coûte

Rien. Tout le logiciel utilisé est ouvert :

| Composant | Licence |
|---|---|
| [Demucs](https://github.com/adefossez/demucs) — séparation de stems | MIT |
| [ACE-Step](https://github.com/ace-step/ACE-Step) — génération musicale | Apache 2.0 |
| [librosa](https://librosa.org/) — analyse | ISC |
| [Gradio](https://gradio.app/) — interface | Apache 2.0 |

Les modèles ACE-Step et Demucs sont entraînés sur de la musique sous licence et
leurs auteurs autorisent l'usage commercial des sorties. En revanche, RemixLab
ne dit rien sur les droits de ton fichier d'entrée : remixer une instrumentale
qui ne t'appartient pas reste soumis à l'autorisation de son auteur, exactement
comme avec n'importe quel autre outil.
