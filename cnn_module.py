"""
Module 1 : reconnaissance des coups de cricket (ResNet50 fine-tune, PyTorch).

Pages : Accueil, Analyser des images, Resultats (+ detail d'une image), Historique.
Le style est dans style_cnn.css (aucun CSS dans ce fichier).
"""
import csv
import tempfile
import html as _html
import io
import json
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
_CLASSES_HISTORIQUE = ["drive", "legglance-flick", "pullshot", "sweep"]
_DOSSIER_HISTORIQUE = None


def dossier_historique():
    global _DOSSIER_HISTORIQUE
    if _DOSSIER_HISTORIQUE is not None:
        return _DOSSIER_HISTORIQUE
    for candidat in [BASE_DIR / "historique_stockage", Path(tempfile.gettempdir()) / "ntantame_historique"]:
        try:
            candidat.mkdir(parents=True, exist_ok=True)
            sonde = candidat / ".ecriture_ok"
            sonde.write_text("ok", encoding="utf-8")
            sonde.unlink()
            _DOSSIER_HISTORIQUE = candidat
            return candidat
        except Exception:
            continue
    _DOSSIER_HISTORIQUE = BASE_DIR
    return BASE_DIR


def fichier_historique_cnn():
    return dossier_historique() / "historique_cnn.csv"


def dossier_images_cnn():
    return dossier_historique() / "historique_images_cnn"
FORMATS = ["jpg", "jpeg", "png", "webp", "bmp"]
ACCENT = "#059669"
GRIS = "#cbd5e1"

# --------------------------------------------------------------------------------------
# Description des coups (les cles sont les noms de classes du notebook)
# --------------------------------------------------------------------------------------
COUPS = {
    "drive": {
        "nom": "Drive", "emoji": "🏏", "couleur": "#059669",
        "resume": "Coup offensif joué avec la batte verticale, face au lanceur : la balle est envoyée au sol, "
                  "vers l'avant du batteur.",
        "indices": ["pied avant avancé, genou fléchi", "batte qui descend verticalement puis finit haut après l'impact",
                    "tête stable, regard sur la balle"],
    },
    "legglance-flick": {
        "nom": "Leg glance / Flick", "emoji": "🌀", "couleur": "#0ea5e9",
        "resume": "Coup léger du poignet qui dévie la balle vers le côté jambe (leg side), derrière le batteur : "
                  "la balle est « caressée » plutôt que frappée.",
        "indices": ["batte inclinée, face tournée vers le côté jambe", "mouvement des poignets plus que des épaules",
                    "corps légèrement ouvert"],
    },
    "pullshot": {
        "nom": "Pull shot", "emoji": "💥", "couleur": "#f59e0b",
        "resume": "Coup horizontal joué sur une balle courte : le batteur pivote et tire la balle vers le côté jambe, "
                  "la batte à plat.",
        "indices": ["batte à peu près horizontale, à hauteur de taille ou d'épaule", "rotation marquée du buste",
                    "poids du corps sur le pied arrière"],
    },
    "sweep": {
        "nom": "Sweep", "emoji": "🧹", "couleur": "#8b5cf6",
        "resume": "Coup balayé joué sur une balle lente et pleine : le batteur plie ou pose un genou au sol et "
                  "balaye la balle à plat vers le côté jambe.",
        "indices": ["genou avant plié ou au sol, silhouette basse", "batte qui balaye à plat près du sol",
                    "tête penchée vers la balle"],
    },
}


def infos_coup(cle):
    """Informations d'affichage d'une classe (avec valeurs par defaut si la classe est inconnue)."""
    base = COUPS.get(cle, {})
    return {
        "nom": base.get("nom", str(cle).replace("-", " ").title()),
        "emoji": base.get("emoji", "🏏"),
        "couleur": base.get("couleur", ACCENT),
        "resume": base.get("resume", "Type de coup reconnu par le modèle."),
        "indices": base.get("indices", []),
    }


# --------------------------------------------------------------------------------------
# Petits utilitaires
# --------------------------------------------------------------------------------------
def html(texte):
    """Met un bloc HTML sur une seule ligne (evite que Markdown le prenne pour du code)."""
    return "".join(ligne.strip() for ligne in texte.strip().splitlines())


def esc(texte):
    return _html.escape(str(texte))


def pct(x, decimales=1):
    return f"{x * 100:.{decimales}f}".replace(".", ",") + " %"


def charger_css(nom):
    """Injecte la feuille de style du module."""
    chemin = BASE_DIR / nom
    if chemin.exists():
        st.html(f"<style>{chemin.read_text(encoding='utf-8')}</style>")


def relancer():
    if hasattr(st, "rerun"):
        st.rerun()
    else:  # anciennes versions de Streamlit
        st.experimental_rerun()


def trouver(nom):
    for dossier in ("artefacts", ""):
        chemin = BASE_DIR / dossier / nom
        if chemin.exists():
            return chemin
    return None


# --------------------------------------------------------------------------------------
# Modele, prediction, Grad-CAM
# --------------------------------------------------------------------------------------
class ModeleResNetCricket(nn.Module):
    """ResNet50 pré-entraîné dont la tête d'origine est remplacée par un classifieur pour nos coups.

    Même structure que dans le notebook CNN (backbone sans le pooling final ni le fc d'origine,
    suivi d'un pooling moyen adaptatif puis d'un classifieur Aplatir, Dropout, Linéaire),
    pour pouvoir charger exactement les poids sauvegardés du modèle ResNet50 fine-tuné.
    """

    def __init__(self, nbre_classes, dropout=0.3):
        super().__init__()
        base = models.resnet50(weights=None)
        self.features = nn.Sequential(*list(base.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2048, nbre_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele():
    chemin_poids = trouver("cricket_resnet50.pt")
    chemin_config = trouver("model_config.json")
    if chemin_poids is None or chemin_config is None:
        raise FileNotFoundError(
            "Fichiers du modèle introuvables : placez cricket_resnet50.pt et model_config.json "
            "dans le dossier « artefacts » (ils sont créés par la cellule de sauvegarde du notebook CNN)."
        )
    with open(chemin_config, encoding="utf-8") as f:
        config = json.load(f)
    # les notebooks écrivent tantôt "classes", tantôt "class_names"
    classes = list(config.get("classes") or config.get("class_names"))
    config["classes"] = classes
    dropout = float(config.get("dropout", 0.3))
    modele = ModeleResNetCricket(len(classes), dropout=dropout)
    try:
        etat = torch.load(chemin_poids, map_location="cpu", weights_only=True)
    except TypeError:  # anciennes versions de PyTorch sans l'argument weights_only
        etat = torch.load(chemin_poids, map_location="cpu")
    modele.load_state_dict(etat)
    modele.eval()
    return modele, config


def preparer(image, config):
    taille_config = config.get("img_size", 224)
    taille = int(taille_config[0]) if isinstance(taille_config, (list, tuple)) else int(taille_config)
    transformation = transforms.Compose([
        transforms.Resize((taille, taille)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.get("mean", [0.485, 0.456, 0.406]),
                             std=config.get("std", [0.229, 0.224, 0.225])),
    ])
    return transformation(image).unsqueeze(0)


def predire(image, modele, config):
    """Retourne les probabilites de chaque classe (tableau numpy)."""
    with torch.no_grad():
        logits = modele(preparer(image, config))
        return torch.softmax(logits, dim=1)[0].numpy()


def grad_cam(modele, image, config, indice_classe):
    """Carte Grad-CAM (valeurs entre 0 et 1) pour la classe demandee."""
    activations = {}

    def capter(module, entree, sortie):
        activations["a"] = sortie

    couche = modele.features[-1]
    poignee = couche.register_forward_hook(capter)
    try:
        with torch.enable_grad():
            logits = modele(preparer(image, config))
            score = logits[0, indice_classe]
            gradients = torch.autograd.grad(score, activations["a"])[0]
    finally:
        poignee.remove()
    poids = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((poids * activations["a"]).sum(dim=1))[0].detach().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def cam_vers_image(cam, taille):
    """Agrandit la carte Grad-CAM a la taille de l'image (lissage bicubique)."""
    petite = Image.fromarray(np.uint8(255 * cam))
    grande = petite.resize(taille, Image.BICUBIC)
    return np.asarray(grande, dtype=np.float32) / 255.0


def superposer(image, cam, intensite=0.55):
    """Image + carte de chaleur (rouge = zone tres determinante)."""
    carte = cam_vers_image(cam, image.size)
    try:
        couleurs = matplotlib.colormaps["jet"](carte)[..., :3]
    except Exception:
        couleurs = plt.get_cmap("jet")(carte)[..., :3]
    base = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    poids = (intensite * carte)[..., None]
    return np.clip((1 - poids) * base + poids * couleurs, 0, 1)


def decrire_zone(cam):
    """Decrit en francais ou se situe la zone la plus determinante."""
    hauteur, largeur = cam.shape
    total = cam.sum() + 1e-8
    cx = (cam.sum(axis=0) * np.arange(largeur)).sum() / total / max(largeur - 1, 1)
    cy = (cam.sum(axis=1) * np.arange(hauteur)).sum() / total / max(hauteur - 1, 1)
    horizontal = "gauche" if cx < 0.38 else "droite" if cx > 0.62 else "centre"
    vertical = "haute" if cy < 0.38 else "basse" if cy > 0.62 else "milieu"
    if horizontal == "centre" and vertical == "milieu":
        lieu = "le centre de l'image"
    elif vertical == "milieu":
        lieu = f"la partie {horizontal} de l'image"
    elif horizontal == "centre":
        lieu = f"la partie {vertical} de l'image"
    else:
        lieu = f"la partie {vertical} {horizontal} de l'image"
    part_active = float((cam >= 0.5).mean())
    au_bord = cx < 0.12 or cx > 0.88 or cy < 0.12 or cy > 0.88
    return lieu, part_active, au_bord


def niveau_confiance(p):
    if p >= 0.90:
        return "très élevée"
    if p >= 0.75:
        return "élevée"
    if p >= 0.55:
        return "modérée"
    return "faible"


def construire_explication(entree, classes, cam):
    """Liste de (icone, texte) expliquant la prediction, a partir des probabilites et du Grad-CAM."""
    probas = entree["probas"]
    ordre = sorted(probas, key=probas.get, reverse=True)
    premiere, deuxieme = ordre[0], ordre[1]
    p1, p2 = probas[premiere], probas[deuxieme]
    nom1, nom2 = infos_coup(premiere)["nom"], infos_coup(deuxieme)["nom"]
    lignes = [("🎯", f"Le modèle classe cette image en <b>{esc(nom1)}</b> avec une confiance de "
                     f"<b>{pct(p1)}</b> (confiance {niveau_confiance(p1)}).")]
    ecart = (p1 - p2) * 100
    if ecart < 15:
        lignes.append(("⚠️", f"La deuxième hypothèse, <b>{esc(nom2)}</b> ({pct(p2)}), est très proche "
                             f"(seulement {ecart:.0f} points d'écart) : le modèle hésite, à interpréter avec prudence."))
    else:
        lignes.append(("📊", f"La deuxième hypothèse est <b>{esc(nom2)}</b> ({pct(p2)}), "
                             f"à {ecart:.0f} points derrière : la décision est assez nette."))
    lieu, part_active, au_bord = decrire_zone(cam)
    if part_active > 0.55:
        etendue = "L'attention du modèle est <b>diffuse</b> : il s'appuie sur une grande partie de l'image."
    elif part_active < 0.12:
        etendue = "L'attention du modèle est <b>très concentrée</b> sur une petite zone."
    else:
        etendue = "L'attention du modèle est <b>localisée</b> sur une zone précise."
    lignes.append(("🔥", f"Les zones les plus déterminantes (en rouge sur la carte) se trouvent surtout dans "
                         f"<b>{lieu}</b>. {etendue}"))
    if au_bord:
        lignes.append(("🔎", "La zone chaude est près du bord de l'image : vérifiez qu'elle correspond bien au "
                             "batteur et pas au décor (public, panneaux), ce que le modèle peut parfois utiliser à tort."))
    info = infos_coup(premiere)
    if info["indices"]:
        lignes.append(("🏏", f"Un <b>{esc(nom1)}</b> se reconnaît typiquement à : " + " ; ".join(info["indices"]) + "."))
    lignes.append(("ℹ️", "Grad-CAM montre <b>où</b> le modèle regarde, pas forcément <b>pourquoi</b> : "
                         "c'est un indice, pas une preuve."))
    return lignes


# --------------------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------------------
def style_axes(ax):
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color("#e2e8f0")
    ax.tick_params(colors="#475569", labelsize=9, length=0)


def figure_probabilites(probas):
    ordre = sorted(probas, key=probas.get)            # du plus petit au plus grand (le meilleur sera en haut)
    noms = [infos_coup(c)["nom"] for c in ordre]
    valeurs = [probas[c] * 100 for c in ordre]
    couleurs = [infos_coup(c)["couleur"] if i == len(ordre) - 1 else GRIS for i, c in enumerate(ordre)]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    barres = ax.barh(noms, valeurs, color=couleurs, height=0.62)
    for barre, v in zip(barres, valeurs):
        ax.text(min(v + 2, 99), barre.get_y() + barre.get_height() / 2, f"{v:.1f} %".replace(".", ","),
                va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilité (%)", color="#475569", fontsize=9)
    style_axes(ax)
    ax.grid(axis="x", color="#eef2f7")
    ax.set_axisbelow(True)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def figure_gradcam(image, cam, titre):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(superposer(image, cam))
    ax.set_title(titre, fontsize=10.5, fontweight="bold", color="#0f172a", pad=8)
    ax.axis("off")
    fig.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def figure_repartition(historique):
    comptes = {}
    for e in historique:
        comptes[e["classe"]] = comptes.get(e["classe"], 0) + 1
    cles = sorted(comptes, key=comptes.get, reverse=True)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar([infos_coup(c)["nom"] for c in cles], [comptes[c] for c in cles],
           color=[infos_coup(c)["couleur"] for c in cles], width=0.6)
    for i, c in enumerate(cles):
        ax.text(i, comptes[c] + 0.03 * max(comptes.values()), str(comptes[c]), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nombre d'images", color="#475569", fontsize=9)
    style_axes(ax)
    ax.grid(axis="y", color="#eef2f7")
    ax.set_axisbelow(True)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def afficher_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Etat de session et navigation
# --------------------------------------------------------------------------------------
def charger_historique_cnn():
    entrees = []
    fichier = fichier_historique_cnn()
    if not fichier.exists():
        fichier = BASE_DIR / "historique_cnn.csv"
    if not fichier.exists():
        return entrees
    try:
        with open(fichier, newline="", encoding="utf-8") as f:
            for ligne in csv.DictReader(f):
                chemin_image = dossier_images_cnn() / Path(ligne["image"]).name
                if not chemin_image.exists():
                    chemin_image = BASE_DIR / ligne["image"]
                if not chemin_image.exists():
                    continue
                entrees.append({
                    "id": ligne["id"], "nom": ligne["nom"], "date": ligne["date"],
                    "classe": ligne["classe"], "confiance": float(ligne["confiance"]),
                    "probas": {c: float(ligne[f"proba_{c}"]) for c in _CLASSES_HISTORIQUE},
                    "image": chemin_image.read_bytes(),
                })
    except Exception:
        return []
    return list(reversed(entrees))


def sauvegarder_entree_cnn(entree):
    try:
        dossier_images = dossier_images_cnn()
        dossier_images.mkdir(parents=True, exist_ok=True)
        nom_image = entree["id"] + ".jpg"
        (dossier_images / nom_image).write_bytes(entree["image"])
        fichier = fichier_historique_cnn()
        existe = fichier.exists()
        with open(fichier, "a", newline="", encoding="utf-8") as f:
            ecrivain = csv.writer(f)
            if not existe:
                ecrivain.writerow(["id", "date", "nom", "classe", "confiance"]
                                  + [f"proba_{c}" for c in _CLASSES_HISTORIQUE] + ["image"])
            ecrivain.writerow([entree["id"], entree["date"], entree["nom"], entree["classe"], entree["confiance"]]
                              + [entree["probas"].get(c, 0.0) for c in _CLASSES_HISTORIQUE]
                              + [nom_image])
        if "cnn_erreur_stockage" in st.session_state:
            del st.session_state["cnn_erreur_stockage"]
    except Exception as e:
        try:
            st.session_state["cnn_erreur_stockage"] = str(e)
        except Exception:
            pass


def effacer_historique_cnn_disque():
    for fichier in [fichier_historique_cnn(), BASE_DIR / "historique_cnn.csv"]:
        try:
            if fichier.exists():
                fichier.unlink()
        except Exception:
            pass
    for dossier in [dossier_images_cnn(), BASE_DIR / "historique_images_cnn"]:
        try:
            if dossier.exists():
                for f in dossier.glob("*"):
                    f.unlink()
        except Exception:
            pass


def initialiser_etat():
    defauts = {"cnn_page": "accueil", "cnn_historique": charger_historique_cnn(), "cnn_lot": [], "cnn_detail_id": None,
               "cnn_upload_n": 0, "cnn_cam_cache": {}, "cnn_erreurs": []}
    for cle, valeur in defauts.items():
        if cle not in st.session_state:
            st.session_state[cle] = valeur


def aller(page):
    st.session_state.cnn_page = page


def voir_detail(identifiant):
    st.session_state.cnn_detail_id = identifiant
    st.session_state.cnn_page = "detail"


def vider_historique():
    effacer_historique_cnn_disque()
    st.session_state.cnn_historique = []
    st.session_state.cnn_lot = []
    st.session_state.cnn_cam_cache = {}
    st.session_state.cnn_page = "accueil"


def entree_par_id(identifiant):
    for e in st.session_state.cnn_historique:
        if e["id"] == identifiant:
            return e
    return None


def afficher_entete(retour_accueil):
    colonne_titre, colonne_retour = st.columns([5, 1.4])
    with colonne_titre:
        st.markdown(html("""
            <div class="entete-module">
              <div class="entete-icone">🏏</div>
              <div>
                <div class="entete-titre">Module 1 · Coups de cricket</div>
                <div class="entete-sous">Classification d'images avec ResNet50 et explications Grad-CAM</div>
              </div>
            </div>"""), unsafe_allow_html=True)
    with colonne_retour:
        st.button("Accueil plateforme", icon=":material/arrow_back:", key="cnn_retour_plateforme",
                  on_click=retour_accueil, width="stretch")


def afficher_navigation():
    pages = [("accueil", ":material/home: Accueil"), ("analyser", ":material/upload_file: Analyser"),
             ("resultats", ":material/analytics: Résultats"), ("historique", ":material/history: Historique")]
    actuelle = st.session_state.cnn_page
    active = "resultats" if actuelle == "detail" else actuelle
    colonnes = st.columns(len(pages))
    for (cle, libelle), colonne in zip(pages, colonnes):
        with colonne:
            with st.container(horizontal_alignment="center"):
                st.button(libelle, key=f"cnn_nav_{cle}", on_click=aller, args=(cle,), width="content",
                          type="primary" if cle == active else "secondary")


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_accueil(config):
    classes = list(config["classes"]) if config else list(COUPS)
    st.markdown(html("""
        <div class="bandeau">
          <h2>Quel coup vient de jouer ce batteur ?</h2>
          <p>Ce module reconnaît automatiquement le <b>type de coup de cricket</b> joué par un batteur à partir d'une
          simple photographie, et vous montre <b>où le modèle a regardé</b> pour décider.</p>
        </div>"""), unsafe_allow_html=True)

    st.markdown('<div class="titre-section">Les coups reconnus</div>', unsafe_allow_html=True)
    colonnes = st.columns(len(classes))
    for colonne, cle in zip(colonnes, classes):
        info = infos_coup(cle)
        with colonne:
            st.markdown(html(f"""
                <div class="carte carte-coup" style="border-top: 4px solid {info['couleur']}">
                  <div class="coup-emoji">{info['emoji']}</div>
                  <div class="coup-nom">{esc(info['nom'])}</div>
                  <div class="coup-texte">{esc(info['resume'])}</div>
                </div>"""), unsafe_allow_html=True)

    st.markdown('<div class="titre-section">Comment ça marche ?</div>', unsafe_allow_html=True)
    etapes = [("1", "Chargez vos images", "Autant de photos que vous voulez (JPG, PNG, WEBP)."),
              ("2", "Lancez l'analyse", "Le modèle classe chaque image et donne une probabilité par coup."),
              ("3", "Consultez les résultats", "Un tableau récapitulatif avec le coup détecté pour chaque image."),
              ("4", "Comprenez la décision", "Le bouton « Voir en détail » montre la carte Grad-CAM et l'explication.")]
    colonnes = st.columns(4)
    for colonne, (numero, titre, texte) in zip(colonnes, etapes):
        with colonne:
            st.markdown(html(f"""
                <div class="carte etape-carte">
                  <div class="etape-numero">{numero}</div>
                  <div class="etape-titre">{titre}</div>
                  <div class="etape-texte">{texte}</div>
                </div>"""), unsafe_allow_html=True)

    gauche, droite = st.columns([1, 1])
    with gauche:
        st.markdown('<div class="titre-section">À propos du modèle</div>', unsafe_allow_html=True)
        lignes = ["<li><b>Architecture</b> : ResNet50 pré-entraîné sur ImageNet, puis affiné (fine-tuning) "
                  "sur des images de coups de cricket.</li>",
                  "<li><b>Explication</b> : méthode Grad-CAM (carte de chaleur des zones décisives).</li>"]
        if config and "accuracy_test" in config:
            lignes.append(f"<li><b>Exactitude sur le jeu de test du notebook</b> : {pct(float(config['accuracy_test']))} "
                          f"sur {config.get('n_test', '?')} images (elle peut être optimiste si des images quasi "
                          f"identiques existent entre l'apprentissage et le test).</li>")
        if config and "accuracy_test_honnete" in config:
            lignes.append(f"<li><b>Estimation prudente</b> (images sans voisin proche dans l'entraînement) : "
                          f"{pct(float(config['accuracy_test_honnete']))}.</li>")
        st.markdown(f'<div class="carte"><ul class="liste">{"".join(lignes)}</ul></div>', unsafe_allow_html=True)
    with droite:
        st.markdown('<div class="titre-section">Bon à savoir</div>', unsafe_allow_html=True)
        st.markdown(html("""
            <div class="carte"><ul class="liste">
              <li>Les images analysées sont conservées dans l'historique de l'application sur ce serveur, même après rechargement de la page.</li>
              <li>Le modèle est plus fiable sur des photos où <b>le batteur est bien visible</b>.</li>
              <li>Une confiance faible ou deux classes proches signalent un cas ambigu.</li>
            </ul></div>"""), unsafe_allow_html=True)

    with st.container(horizontal_alignment="center"):
        st.button("Commencer : charger des images", icon=":material/arrow_forward:", key="cnn_start",
                  type="primary", width="content", on_click=aller, args=("analyser",))


def analyser_fichiers(fichiers, modele, config):
    classes = list(config["classes"])
    nouveaux, erreurs = [], []
    barre = st.progress(0)
    for i, fichier in enumerate(fichiers):
        try:
            image = Image.open(io.BytesIO(fichier.getvalue())).convert("RGB")
        except Exception:
            erreurs.append(fichier.name)
            continue
        image.thumbnail((640, 640))
        tampon = io.BytesIO()
        image.save(tampon, format="JPEG", quality=88)
        octets = tampon.getvalue()
        image_stockee = Image.open(io.BytesIO(octets)).convert("RGB")     # ce qui sera revu au detail
        probas = predire(image_stockee, modele, config)
        indice = int(np.argmax(probas))
        nouveaux.append({
            "id": uuid.uuid4().hex[:8], "nom": fichier.name,
            "date": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "classe": classes[indice], "confiance": float(probas[indice]),
            "probas": {c: float(p) for c, p in zip(classes, probas)}, "image": octets,
        })
        barre.progress((i + 1) / len(fichiers))
    barre.empty()
    return nouveaux, erreurs


def page_analyser(modele, config):
    st.markdown(html("""
        <div class="bandeau bandeau-petit">
          <h2>Charger des images</h2>
          <p>Déposez une ou plusieurs photos de batteurs en action. Vous pouvez en charger autant que vous voulez.</p>
        </div>"""), unsafe_allow_html=True)

    fichiers = st.file_uploader("Glissez vos images ici ou cliquez pour parcourir", type=FORMATS,
                                accept_multiple_files=True, key=f"cnn_upload_{st.session_state.cnn_upload_n}")
    if st.session_state.cnn_erreurs:
        st.warning("Images illisibles ignorées : " + ", ".join(st.session_state.cnn_erreurs))
        st.session_state.cnn_erreurs = []

    if not fichiers:
        st.info("Aucune image chargée pour le moment.")
        return

    st.markdown(f'<div class="titre-section">{len(fichiers)} image(s) prête(s) à être analysée(s)</div>',
                unsafe_allow_html=True)
    colonnes = st.columns(6)
    for i, fichier in enumerate(fichiers[:12]):
        with colonnes[i % 6]:
            st.image(fichier.getvalue())
    if len(fichiers) > 12:
        st.caption(f"… et {len(fichiers) - 12} autre(s) image(s).")

    with st.container(horizontal_alignment="center"):
        lancement = st.button(f"Classer les {len(fichiers)} image(s)", icon=":material/search:", key="cnn_lancer",
                              type="primary", width="content")
    if lancement:
        nouveaux, erreurs = analyser_fichiers(fichiers, modele, config)
        for entree in nouveaux:
            sauvegarder_entree_cnn(entree)
        if nouveaux:
            st.session_state.cnn_lot = [e["id"] for e in nouveaux]
            st.session_state.cnn_historique = list(reversed(nouveaux)) + st.session_state.cnn_historique
            st.session_state.cnn_erreurs = erreurs
            st.session_state.cnn_upload_n += 1
            st.session_state.cnn_page = "resultats"
            relancer()
        else:
            st.error("Aucune image n'a pu être lue.")


def page_resultats():
    lot = [entree_par_id(i) for i in st.session_state.cnn_lot]
    lot = [e for e in lot if e is not None]
    st.markdown(html("""
        <div class="bandeau bandeau-petit">
          <h2>Résultats de l'analyse</h2>
          <p>Le type de coup détecté pour chaque image. Cliquez sur « Voir en détail » pour comprendre la décision.</p>
        </div>"""), unsafe_allow_html=True)
    if not lot:
        st.info("Aucune analyse récente. Chargez des images pour commencer.")
        with st.container(horizontal_alignment="center"):
            st.button("Charger des images", icon=":material/upload_file:", key="cnn_res_vers_analyser",
                      type="primary", width="content", on_click=aller, args=("analyser",))
        return

    comptes = {}
    for e in lot:
        comptes[e["classe"]] = comptes.get(e["classe"], 0) + 1
    resume = " · ".join(f"{infos_coup(c)['emoji']} {n} {infos_coup(c)['nom']}" for c, n in comptes.items())
    st.markdown(f'<div class="resume-lot"><b>{len(lot)} image(s)</b> analysée(s) — {resume}</div>', unsafe_allow_html=True)

    for e in lot:
        info = infos_coup(e["classe"])
        ordre = sorted(e["probas"], key=e["probas"].get, reverse=True)[:3]
        top3 = "".join(f'<span class="mini-proba">{esc(infos_coup(c)["nom"])} {pct(e["probas"][c], 0)}</span>' for c in ordre)
        colonne_image, colonne_texte, colonne_bouton = st.columns([1.1, 3.2, 1.3])
        with colonne_image:
            st.image(e["image"])
        with colonne_texte:
            st.markdown(html(f"""
                <span class="ligne-resultat"></span>
                <div class="res-fichier">{esc(e['nom'])}</div>
                <div class="res-classe" style="color:{info['couleur']}">{info['emoji']} {esc(info['nom'])}</div>
                <div class="barre"><div class="barre-remplie" style="width:{e['confiance'] * 100:.0f}%;
                  background:{info['couleur']}"></div></div>
                <div class="res-confiance">Confiance : <b>{pct(e['confiance'])}</b> ({niveau_confiance(e['confiance'])})</div>
                <div class="mini-probas">{top3}</div>"""), unsafe_allow_html=True)
        with colonne_bouton:
            st.button("Voir en détail", icon=":material/arrow_forward:", key=f"cnn_detail_{e['id']}",
                      on_click=voir_detail, args=(e["id"],), type="primary", width="stretch")


def calculer_cartes(entree, modele, config):
    """Grad-CAM de la classe predite et de la 2e classe (mis en cache dans la session)."""
    cache = st.session_state.cnn_cam_cache
    if entree["id"] not in cache:
        classes = list(config["classes"])
        image = Image.open(io.BytesIO(entree["image"])).convert("RGB")
        ordre = sorted(entree["probas"], key=entree["probas"].get, reverse=True)
        cache[entree["id"]] = {
            "premiere": grad_cam(modele, image, config, classes.index(ordre[0])),
            "deuxieme": grad_cam(modele, image, config, classes.index(ordre[1])),
        }
    return cache[entree["id"]]


def page_detail(modele, config):
    entree = entree_par_id(st.session_state.cnn_detail_id)
    if entree is None:
        st.info("Image introuvable. Retournez aux résultats.")
        st.button("Résultats", icon=":material/arrow_back:", key="cnn_det_vide",
                  on_click=aller, args=("resultats",), width="content")
        return
    info = infos_coup(entree["classe"])
    image = Image.open(io.BytesIO(entree["image"])).convert("RGB")
    with st.spinner("Calcul de la carte Grad-CAM…"):
        cartes = calculer_cartes(entree, modele, config)

    st.button("Retour aux résultats", icon=":material/arrow_back:", key="cnn_det_retour",
              on_click=aller, args=("resultats",), width="content")
    st.markdown(html(f"""
        <div class="bandeau bandeau-petit" style="border-left: 6px solid {info['couleur']}">
          <h2>{info['emoji']} {esc(info['nom'])} <span class="pastille">{pct(entree['confiance'])}</span></h2>
          <p>Image analysée : <b>{esc(entree['nom'])}</b> · {esc(entree['date'])}</p>
        </div>"""), unsafe_allow_html=True)

    colonne1, colonne2, colonne3 = st.columns([1, 1, 1.15])
    with colonne1:
        st.markdown('<div class="titre-section">Image analysée</div>', unsafe_allow_html=True)
        st.image(entree["image"])
    with colonne2:
        st.markdown('<div class="titre-section">Zones décisives (Grad-CAM)</div>', unsafe_allow_html=True)
        afficher_figure(figure_gradcam(image, cartes["premiere"], f"Pourquoi « {info['nom']} » ?"))
    with colonne3:
        st.markdown('<div class="titre-section">Probabilités par coup</div>', unsafe_allow_html=True)
        afficher_figure(figure_probabilites(entree["probas"]))

    st.markdown('<div class="titre-section">Explication de la décision</div>', unsafe_allow_html=True)
    lignes = construire_explication(entree, list(config["classes"]), cartes["premiere"])
    puces = "".join(f'<div class="explication-ligne"><span class="explication-icone">{icone}</span>'
                    f'<span>{texte}</span></div>' for icone, texte in lignes)
    st.markdown(f'<div class="carte">{puces}</div>', unsafe_allow_html=True)

    ordre = sorted(entree["probas"], key=entree["probas"].get, reverse=True)
    info2 = infos_coup(ordre[1])
    with st.expander(f"Pourquoi pas « {info2['nom']} » ? (deuxième hypothèse : {pct(entree['probas'][ordre[1]])})"):
        c1, c2 = st.columns([1, 1.4])
        with c1:
            afficher_figure(figure_gradcam(image, cartes["deuxieme"], f"Où regarde-t-il pour « {info2['nom']} » ?"))
        with c2:
            st.markdown(html(f"""
                <div class="carte"><p>{esc(info2['resume'])}</p>
                <p>Comparez cette carte avec celle de la classe retenue : si les zones sont très différentes, le modèle
                a trouvé dans l'image des éléments plus compatibles avec <b>{esc(info['nom'])}</b>. Si elles se
                ressemblent, les deux coups sont visuellement proches pour lui.</p></div>"""), unsafe_allow_html=True)

    st.markdown(html("""
        <div class="legende">Lecture de la carte : <span class="l-rouge">rouge</span> = zone très déterminante ·
        <span class="l-jaune">jaune / vert</span> = zone moyenne · <span class="l-bleu">bleu</span> = zone peu utilisée.</div>"""),
        unsafe_allow_html=True)


def page_historique():
    historique = st.session_state.cnn_historique
    if st.session_state.get("cnn_erreur_stockage"):
        st.warning("La sauvegarde locale de l'historique a échoué : " + str(st.session_state.cnn_erreur_stockage))
    st.markdown(html("""
        <div class="bandeau bandeau-petit">
          <h2>Historique des prédictions</h2>
          <p>Toutes les images classées, conservées même après rechargement de la page.</p>
        </div>"""), unsafe_allow_html=True)
    if not historique:
        st.info("L'historique est vide. Analysez des images pour le remplir.")
        with st.container(horizontal_alignment="center"):
            st.button("Charger des images", icon=":material/upload_file:", key="cnn_hist_vers_analyser",
                      type="primary", width="content", on_click=aller, args=("analyser",))
        return

    classe_plus_frequente = max({e["classe"] for e in historique}, key=lambda c: sum(e["classe"] == c for e in historique))
    m1, m2, m3 = st.columns(3, border=True)
    m1.metric("Images analysées", len(historique))
    m2.metric("Coup le plus fréquent", infos_coup(classe_plus_frequente)["nom"])
    m3.metric("Confiance moyenne", pct(float(np.mean([e["confiance"] for e in historique]))))

    gauche, droite = st.columns([1.2, 1])
    with gauche:
        filtre = st.multiselect("Filtrer par coup", options=sorted({e["classe"] for e in historique}),
                                format_func=lambda c: infos_coup(c)["nom"], key="cnn_filtre")
    with droite:
        afficher_figure(figure_repartition(historique))

    visibles = [e for e in historique if not filtre or e["classe"] in filtre]
    st.markdown(f'<div class="titre-section">{len(visibles)} image(s)</div>', unsafe_allow_html=True)
    for debut in range(0, len(visibles), 3):
        colonnes = st.columns(3)
        for colonne, e in zip(colonnes, visibles[debut:debut + 3]):
            info = infos_coup(e["classe"])
            with colonne:
                st.image(e["image"])
                st.markdown(html(f"""
                    <div class="carte-histo">
                      <div class="res-classe" style="color:{info['couleur']}">{info['emoji']} {esc(info['nom'])}</div>
                      <div class="res-confiance">{pct(e['confiance'])} · {esc(e['nom'])}</div>
                      <div class="res-date">{esc(e['date'])}</div>
                    </div>"""), unsafe_allow_html=True)
                st.button("Voir en détail", icon=":material/visibility:", key=f"cnn_hist_detail_{e['id']}",
                          on_click=voir_detail, args=(e["id"],), width="stretch")

    classes = sorted({c for e in historique for c in e["probas"]})
    tableau = pd.DataFrame([{"date": e["date"], "fichier": e["nom"], "coup_detecte": infos_coup(e["classe"])["nom"],
                             "confiance": round(e["confiance"], 4),
                             **{f"proba_{c}": round(e["probas"].get(c, 0.0), 4) for c in classes}} for e in historique])
    colonne_a, colonne_b = st.columns(2)
    with colonne_a:
        st.download_button("Exporter l'historique (CSV)", icon=":material/download:",
                           data=tableau.to_csv(index=False).encode("utf-8"),
                           file_name="historique_coups_cricket.csv", mime="text/csv", key="cnn_export", width="stretch")
    with colonne_b:
        st.button("Vider l'historique", icon=":material/delete:", key="cnn_vider",
                  on_click=vider_historique, width="stretch")


# --------------------------------------------------------------------------------------
# Point d'entree du module
# --------------------------------------------------------------------------------------
def afficher(retour_accueil):
    charger_css("style_cnn.css")
    initialiser_etat()
    afficher_entete(retour_accueil)
    afficher_navigation()

    # Le modele n'est necessaire que pour analyser et pour le detail : l'accueil et l'historique marchent sans lui.
    modele, config, erreur = None, None, None
    try:
        modele, config = charger_modele()
    except Exception as e:
        erreur = e

    page = st.session_state.cnn_page
    if page in ("analyser", "detail") and erreur is not None:
        afficher_erreur_modele(erreur)
        return

    if page == "accueil":
        page_accueil(config)
    elif page == "analyser":
        page_analyser(modele, config)
    elif page == "resultats":
        page_resultats()
    elif page == "detail":
        page_detail(modele, config)
    elif page == "historique":
        page_historique()


def afficher_erreur_modele(erreur):
    st.error(f"Le modèle n'a pas pu être chargé. {erreur}")
    st.markdown(html("""
        <div class="carte"><b>Fichiers attendus</b> (créés par la cellule de sauvegarde du notebook CNN) :
        <ul class="liste"><li><code>artefacts/cricket_resnet50.pt</code></li>
        <li><code>artefacts/model_config.json</code></li></ul></div>"""), unsafe_allow_html=True)
