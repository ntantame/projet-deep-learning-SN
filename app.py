"""
Plateforme intelligente : reconnaissance des coups de cricket (CNN) et prevision du cours de Bank of America (GRU).

Lancer avec :  streamlit run app.py
Fichiers :     app.py (accueil + navigation), cnn_module.py, gru_module.py,
               style.css, style_cnn.css, style_gru.css
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Plateforme Deep Learning · Cricket & BAC", page_icon=":material/auto_awesome:",
                   layout="wide", initial_sidebar_state="collapsed")

BASE_DIR = Path(__file__).resolve().parent


def html(texte):
    """Met un bloc HTML sur une seule ligne (evite que Markdown le prenne pour du code)."""
    return "".join(ligne.strip() for ligne in texte.strip().splitlines())


def charger_css(nom):
    """Injecte une feuille de style sans passer par du MarkdownHTML."""
    chemin = BASE_DIR / nom
    if chemin.exists():
        st.html(f"<style>{chemin.read_text(encoding='utf-8')}</style>")


if "module" not in st.session_state:
    st.session_state.module = "accueil"


def ouvrir(module):
    st.session_state.module = module


def retour_accueil():
    ouvrir("accueil")


def page_accueil():
    st.markdown(html("""
        <div class="hero">
          <div class="hero-badge">Projet Deep Learning · M2 Data Science</div>
          <h1>Une plateforme intelligente à deux fonctionnalités</h1>
          <p>Deux modèles de deep learning réunis dans une seule application : l'un <b>reconnaît le type de coup-
            joué par un batteur de cricket</b> à partir d'une image, l'autre <b>prévoit l'évolution du cours de
          Bank of America</b> sur les 20 prochains jours de bourse.</p>
          <div class="chips">
            <span class="chip">PyTorch</span><span class="chip">ResNet50</span><span class="chip">Grad-CAM</span>
            <span class="chip">GRU</span><span class="chip">Séries temporelles</span><span class="chip">Streamlit</span>
          </div>
        </div>"""), unsafe_allow_html=True)

    # Bande de chiffres clés : donne du rythme et remplit la largeur de la page.
    st.markdown('<div class="titre-section">La plateforme en un coup d’œil</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4, border=True)
    m1.metric("Modules", "2", "CNN + GRU")
    m2.metric("Classes de coups", "4", "Jeu de données cricket")
    m3.metric("Horizon de prévision", "20 jours", "Cours de BAC")
    m4.metric("Images conservées", "4 722", "Après nettoyage")

    st.markdown('<div class="titre-section">Choisissez une fonctionnalité</div>', unsafe_allow_html=True)
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.markdown(html("""
            <div class="carte-module cnn">
              <div class="carte-module-icone">🏏</div>
              <div class="carte-module-numero">Module 1</div>
              <h3>Détection du type de coup de cricket</h3>
              <p>Chargez autant de photos que vous voulez : pour chaque image, le modèle indique le coup joué
              (drive, leg glance / flick, pull shot, sweep) et <b>explique sa décision</b> avec une carte de chaleur.</p>
              <ul>
                <li>Chargement d'images multiples</li>
                <li>Résultat par image avec probabilités</li>
                <li>Détail et explication graphique (Grad-CAM)</li>
                <li>Historique des prédictions</li>
              </ul>
              <div class="carte-module-tags"><span>Classification d'images</span><span>ResNet50</span></div>
            </div>"""), unsafe_allow_html=True)
        st.button("Ouvrir le module 1", icon=":material/image:", key="ouvrir_cnn", type="primary",
                  width="stretch", on_click=ouvrir, args=("cnn",))
    with droite:
        st.markdown(html("""
            <div class="carte-module gru">
              <div class="carte-module-icone">📈</div>
              <div class="carte-module-numero">Module 2</div>
              <h3>Prévision du cours de Bank of America</h3>
              <p>À partir de l'historique récent du cours de clôture, un réseau GRU estime les <b>20 prochains jours de
              bourse</b>, avec une zone d'incertitude, une explication et un comparatif avec une référence naïve.</p>
              <ul>
                <li>Données automatiques, CSV ou saisie manuelle</li>
                <li>Prévision à 20 jours avec graphique</li>
                <li>Explication et fiabilité du modèle</li>
                <li>Historique et mode rétrospective</li>
              </ul>
              <div class="carte-module-tags"><span>Séries temporelles</span><span>GRU</span></div>
            </div>"""), unsafe_allow_html=True)
        st.button("Ouvrir le module 2", icon=":material/show_chart:", key="ouvrir_gru", type="primary",
                  width="stretch", on_click=ouvrir, args=("gru",))

    st.markdown('<div class="titre-section">Comment utiliser la plateforme ?</div>', unsafe_allow_html=True)
    etapes = [(":material/touch_app:", "Choisissez un module", "Cliquez sur l'une des deux cartes ci-dessus."),
              (":material/upload_file:", "Renseignez vos données", "Des images de cricket ou la source des cours boursiers."),
              (":material/insights:", "Lisez et comprenez", "Résultats, graphiques, explications et historique de vos essais.")]
    for colonne, (icone, titre, texte) in zip(st.columns(3, border=True), etapes):
        with colonne:
            st.markdown(f"#### {icone} {titre}")
            st.caption(texte)

    st.markdown(html("""
        <div class="pied">
          Projet Deep Learning · M2 Data Science · Session normale 2026-2027 · NTANTAME DIHEWOU Ted Harris<br>
          Les résultats sont des estimations produites par des modèles statistiques : ils peuvent se tromper, et la prévision
          boursière n'est ni une garantie ni un conseil d'investissement.
        </div>"""), unsafe_allow_html=True)


charger_css("style.css")

module = st.session_state.module
if module == "cnn":
    try:
        import cnn_module
        cnn_module.afficher(retour_accueil)
    except ImportError as erreur:
        st.error(f"Dépendance manquante pour le module 1 : {erreur}")
        st.button("Accueil", icon=":material/arrow_back:", on_click=retour_accueil)

elif module == "gru":
    try:
        import gru_module
        gru_module.afficher(retour_accueil)

    except ImportError as erreur:
        st.error(f"Dépendance manquante pour le module 2 : {erreur}")
        st.button("Accueil", icon=":material/arrow_back:", on_click=retour_accueil)

else:
    page_accueil()
