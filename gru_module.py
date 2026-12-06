"""
Module 2 : prevision a 20 jours du cours de cloture de Bank of America (GRU, PyTorch).

Pages : Accueil, Prediction (formulaire + resultat + explication + graphiques), Historique.
Le style est dans style_gru.css (aucun CSS dans ce fichier).
"""
import html as _html
import io
import json
import re
import tempfile
import uuid
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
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


def fichier_historique_gru():
    return dossier_historique() / "historique_gru.json"
ACCENT = "#4f46e5"
ACCENT_2 = "#06b6d4"
JOURS_BOURSE = CustomBusinessDay(calendar=USFederalHolidayCalendar())
MODES = ["Automatique (Yahoo Finance)", "Importer un fichier CSV", "Saisie manuelle"]


# --------------------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------------------
def html(texte):
    """Met un bloc HTML sur une seule ligne (evite que Markdown le prenne pour du code)."""
    return "".join(ligne.strip() for ligne in texte.strip().splitlines())


def esc(texte):
    return _html.escape(str(texte))


def usd(x, decimales=2):
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",") + " $"


def pct(x, decimales=1, signe=False):
    texte = f"{x * 100:+.{decimales}f}" if signe else f"{x * 100:.{decimales}f}"
    return texte.replace(".", ",") + " %"


def date_fr(d):
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def charger_css(nom):
    chemin = BASE_DIR / nom
    if chemin.exists():
        st.markdown(f"<style>{chemin.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def relancer():
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


def trouver(nom):
    for dossier in ("artefacts_gru", "", "artefacts"):
        chemin = BASE_DIR / dossier / nom
        if chemin.exists():
            return chemin
    return None


# --------------------------------------------------------------------------------------
# Modele (meme architecture que dans le notebook)
# --------------------------------------------------------------------------------------
class GRUForecaster(nn.Module):
    def __init__(self, n_features=1, hidden_size=64, num_layers=2, dropout=0.2, horizon=20):
        super().__init__()
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        sortie, _ = self.gru(x)
        return self.fc(self.dropout(sortie[:, -1, :]))


class EnsembleGRU(nn.Module):
    """Moyenne des sorties de plusieurs GRU (ensemble de graines du notebook).

    Chaque membre voit la même entrée normalisée ; la sortie de l'ensemble est
    la moyenne des sorties (écarts log si representation == « ancre_log »).
    """

    def __init__(self, modeles):
        super().__init__()
        self.modeles = nn.ModuleList(modeles)

    def forward(self, x):
        return torch.stack([m(x) for m in self.modeles]).mean(dim=0)


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_artefacts():
    chemin_modele = trouver("gru_bac.pt")
    chemin_scaler = trouver("scaler_bac.joblib") or trouver("scaler_features.joblib") or trouver("scaler_close.joblib")
    if chemin_modele is None or chemin_scaler is None:
        raise FileNotFoundError("gru_bac.pt et/ou scaler_bac.joblib introuvables (créés par la cellule de "
                                "sauvegarde du notebook GRU).")
    ckpt = torch.load(chemin_modele, map_location="cpu")
    meta = {}
    chemin_meta = trouver("meta_bac.json")
    if chemin_meta is not None:
        with open(chemin_meta, encoding="utf-8") as f:
            meta = json.load(f)
    if isinstance(ckpt, dict) and ("poids" in ckpt or "state_dict" in ckpt):
        poids_brut = ckpt.get("poids", ckpt.get("state_dict"))
        params = dict(ckpt.get("parametres") or ckpt.get("config") or {})
        representation = ckpt.get("representation") or meta.get("representation") or "niveau_absolu"
        alpha = float(ckpt.get("alpha", meta.get("alpha", 1.0)))
    else:                                           # simple state_dict (ancien format)
        poids_brut, params = ckpt, {}
        representation, alpha = meta.get("representation", "niveau_absolu"), float(meta.get("alpha", 1.0))
    # "poids" peut être un state_dict unique (ancien format) ou une liste (ensemble de graines)
    liste_poids = poids_brut if isinstance(poids_brut, (list, tuple)) else [poids_brut]
    poids0 = liste_poids[0]
    n_features = poids0["gru.weight_ih_l0"].shape[1]
    hidden = int(params.get("hidden_size") or poids0["gru.weight_ih_l0"].shape[0] // 3)
    couches = int(params.get("num_layers") or len({k.split("_l")[-1] for k in poids0 if k.startswith("gru.weight_ih_l")}))
    horizon = poids0["fc.weight"].shape[0]
    modeles = []
    for poids in liste_poids:
        membre = GRUForecaster(n_features, hidden, couches, float(params.get("dropout", 0.0)), horizon)
        membre.load_state_dict(poids)
        membre.eval()
        modeles.append(membre)
    modele = modeles[0] if len(modeles) == 1 else EnsembleGRU(modeles)
    scaler = joblib.load(chemin_scaler)
    meta.setdefault("representation", representation)
    meta.setdefault("alpha", alpha)
    if len(modeles) > 1:
        meta.setdefault("ensemble", len(modeles))
    meta.setdefault("window", 60)
    meta.setdefault("horizon", horizon)
    return modele, scaler, meta


# --------------------------------------------------------------------------------------
# Donnees
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def charger_cours(date_ref_iso, jours_apres=45):
    """Cours de cloture de BAC autour d'une date de reference (Yahoo Finance, sinon copie locale)."""
    ref = pd.Timestamp(date_ref_iso)
    debut = (ref - pd.Timedelta(days=320)).strftime("%Y-%m-%d")
    fin = (ref + pd.Timedelta(days=jours_apres + 1)).strftime("%Y-%m-%d")
    try:
        import yfinance as yf
        brut = yf.download("BAC", start=debut, end=fin, auto_adjust=True, progress=False)
        if isinstance(brut.columns, pd.MultiIndex):
            brut.columns = brut.columns.get_level_values(0)
        if brut.empty:
            raise ValueError("téléchargement vide")
        serie = brut["Close"].dropna()
        source = "Yahoo Finance (yfinance)"
    except Exception:
        chemin = trouver("BAC_historique.csv")
        if chemin is None:
            raise RuntimeError("Yahoo Finance est indisponible et BAC_historique.csv est absent : "
                               "importez un fichier CSV ou saisissez les cours manuellement.")
        brut = pd.read_csv(chemin, index_col=0, parse_dates=True)
        serie = brut["Close"].dropna()
        serie.index = pd.to_datetime(serie.index)
        serie = serie.sort_index().loc[debut:fin]
        source = "copie locale BAC_historique.csv"
    serie.index = pd.to_datetime(serie.index).tz_localize(None)
    return serie.sort_index().astype(float), source


def extraire_serie(df):
    """Trouve la colonne de dates et celle des cours de cloture dans un fichier CSV quelconque."""
    noms = {str(c).lower().strip(): c for c in df.columns}
    col_cours = next((noms[k] for k in ("close", "adj close", "clôture", "cloture", "cours", "prix", "price") if k in noms), None)
    col_date = next((noms[k] for k in ("date", "jour", "day", "datetime") if k in noms), None)
    if col_cours is None:
        numeriques = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeriques:
            raise ValueError("Aucune colonne de cours (Close) trouvée dans le fichier.")
        col_cours = numeriques[-1]
    if col_date is None:
        col_date = df.columns[0]
    dates = pd.to_datetime(df[col_date], errors="coerce")
    cours = pd.to_numeric(df[col_cours], errors="coerce")
    serie = pd.Series(cours.to_numpy(), index=dates).dropna()
    serie = serie[~serie.index.isna()]
    if serie.empty:
        raise ValueError("Impossible de lire des dates et des cours dans ce fichier.")
    serie.index = pd.to_datetime(serie.index).tz_localize(None)
    return serie.sort_index().astype(float)


def lire_saisie_manuelle(texte, derniere_date):
    """Transforme un texte (un cours par ligne) en serie datee se terminant a derniere_date (jours de bourse)."""
    morceaux = [m for m in re.split(r"[\s;]+", texte.strip()) if m]
    valeurs = []
    for m in morceaux:
        try:
            valeurs.append(float(m.replace(",", ".")))
        except ValueError:
            raise ValueError(f"Valeur non numérique : « {m} ». Entrez un cours par ligne, avec un point ou une virgule décimale.")
    if not valeurs:
        raise ValueError("Aucun cours saisi.")
    fin = pd.Timestamp(derniere_date)
    jours = pd.date_range(end=fin, periods=len(valeurs), freq=JOURS_BOURSE)
    return pd.Series(valeurs, index=jours, dtype=float)


# --------------------------------------------------------------------------------------
# Prevision
# --------------------------------------------------------------------------------------
def prevoir(modele, scaler, fenetre_cours, meta=None):
    """Prevision (en dollars) et importance de chaque jour d'entree (saillance par gradient).

    Representation « ancre_log » (notebook corrige) : la sortie du GRU est l'ecart
    log au dernier cours, d'ou prix = dernier_cours * exp(alpha * ecart).
    Ancien format « niveau_absolu » : la sortie est un cours normalise inverse.
    """
    meta = meta or {}
    representation = meta.get("representation", "niveau_absolu")
    alpha = float(meta.get("alpha", 1.0))
    x = scaler.transform(pd.DataFrame({"Close": fenetre_cours})).astype(np.float32)
    x_t = torch.tensor(x).unsqueeze(0)
    with torch.no_grad():
        y = modele(x_t).numpy()[0]
    if representation == "ancre_log":
        prix = float(fenetre_cours[-1]) * np.exp(alpha * y)
    else:
        prix = scaler.inverse_transform(y.reshape(-1, 1)).ravel()
    x_g = x_t.clone().requires_grad_(True)
    with torch.enable_grad():
        grad = torch.autograd.grad(modele(x_g).mean(), x_g)[0]
    saillance = np.abs(grad.detach().numpy()[0, :, 0])
    saillance = saillance / (saillance.max() + 1e-12)
    return prix, saillance, float(x[-1, 0])


def calculer_entree(modele, scaler, meta, connu, apres, source, mode):
    """Construit l'enregistrement complet d'une prevision (tout est stocke en listes simples)."""
    fenetre = int(meta["window"])
    horizon = int(meta["horizon"])
    if len(connu) < fenetre:
        raise ValueError(f"Il faut au moins {fenetre} cours de clôture (vous en avez {len(connu)}).")
    valeurs = connu.to_numpy(dtype=float)
    fen = valeurs[-fenetre:]
    prix, saillance, dernier_normalise = prevoir(modele, scaler, fen, meta)
    dernier = float(fen[-1])
    derniere_date = connu.index[-1]

    # Dates : celles des seances deja observees (retrospective), puis jours de bourse suivants
    n_reel = min(len(apres), horizon) if apres is not None else 0
    dates_prev = list(apres.index[:n_reel]) if n_reel else []
    point = dates_prev[-1] if dates_prev else derniere_date
    if len(dates_prev) < horizon:
        dates_prev += list(pd.date_range(point + JOURS_BOURSE, periods=horizon - len(dates_prev), freq=JOURS_BOURSE))

    # Zone d'incertitude : erreur RMSE par horizon mesuree au test (sinon volatilite recente)
    rmse_h = meta.get("rmse_par_horizon")
    if rmse_h and len(rmse_h) == horizon:
        marge = 1.96 * np.array(rmse_h, dtype=float)
        source_bande = "test"
    else:
        rendements = np.diff(np.log(fen))
        marge = 1.96 * rendements.std() * dernier * np.sqrt(np.arange(1, horizon + 1))
        source_bande = "volatilite"

    entree = {
        "id": uuid.uuid4().hex[:8], "horodatage": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "source": source, "mode": mode, "date_ref": derniere_date.strftime("%Y-%m-%d"), "dernier_cours": dernier,
        "dates_hist": [d.strftime("%Y-%m-%d") for d in connu.index[-260:]], "cours_hist": [float(v) for v in valeurs[-260:]],
        "dates_prev": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates_prev], "prix_prevus": [float(v) for v in prix],
        "bas": [float(v) for v in prix - marge], "haut": [float(v) for v in prix + marge], "source_bande": source_bande,
        "saillance": [float(v) for v in saillance], "fenetre": fenetre,
        "hors_plage": bool(dernier_normalise > 1.0 or dernier_normalise < 0.0),
        "realise_dates": [], "realise": [], "erreurs": None,
    }
    if n_reel:
        reel = apres.to_numpy(dtype=float)[:n_reel]
        err = prix[:n_reel] - reel
        err_naif = dernier - reel
        entree["realise_dates"] = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in apres.index[:n_reel]]
        entree["realise"] = [float(v) for v in reel]
        entree["erreurs"] = {
            "n": int(n_reel), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "mape": float(np.mean(np.abs(err / reel))), "mae_naif": float(np.abs(err_naif).mean()),
            "rmse_naif": float(np.sqrt((err_naif ** 2).mean())),
        }
    return entree


def entree_par_id(identifiant):
    for e in st.session_state.gru_historique:
        if e["id"] == identifiant:
            return e
    return None


# --------------------------------------------------------------------------------------
# Explication en francais
# --------------------------------------------------------------------------------------
def qualifier_variation(v):
    a = abs(v)
    force = "quasi stable" if a < 0.01 else "légère" if a < 0.03 else "modérée" if a < 0.06 else "marquée"
    if force == "quasi stable":
        return "un cours quasi stable"
    return f"une {force} {'hausse' if v > 0 else 'baisse'}"


def construire_explication(e, meta, scaler):
    c = np.array(e["cours_hist"], dtype=float)
    fen = c[-e["fenetre"]:]
    prix = np.array(e["prix_prevus"], dtype=float)
    dernier = e["dernier_cours"]
    variation = prix[-1] / dernier - 1
    items = [("🔮", f"Le GRU estime que le cours passera de <b>{usd(dernier)}</b> (clôture du {date_fr(e['date_ref'])}) à "
                    f"<b>{usd(prix[-1])}</b> dans {len(prix)} jours de bourse, soit <b>{pct(variation, signe=True)}</b> : "
                    f"{qualifier_variation(variation)}.")]

    var_fen = fen[-1] / fen[0] - 1
    var_20 = fen[-1] / fen[-21] - 1 if len(fen) > 21 else var_fen
    vol = np.diff(np.log(fen)).std() * np.sqrt(252)
    items.append(("📈", f"<b>Ce que le modèle observe :</b> sur les {len(fen)} derniers jours, le cours a varié de "
                        f"<b>{pct(var_fen, signe=True)}</b> (de {usd(fen[0])} à {usd(fen[-1])}), dont "
                        f"<b>{pct(var_20, signe=True)}</b> sur les 20 derniers jours. La volatilité annualisée est d'environ "
                        f"<b>{pct(vol, 0)}</b>."))
    amplitude = fen.max() - fen.min()
    if amplitude > 0:
        position = (fen[-1] - fen.min()) / amplitude
        items.append(("📍", f"Le dernier cours se situe à <b>{pct(position, 0)}</b> de l'amplitude de la fenêtre "
                            f"(0 % = point le plus bas, 100 % = point le plus haut)."))

    s = np.array(e["saillance"], dtype=float)
    part_recente = s[-10:].sum() / (s.sum() + 1e-12)
    top = np.argsort(s)[::-1][:3]
    jours_top = ", ".join(f"J-{len(s) - int(i)}" for i in sorted(top, reverse=True))
    items.append(("🧠", f"<b>Jours les plus influents :</b> {pct(part_recente, 0)} de l'influence vient des 10 derniers "
                        f"jours ; les jours qui pèsent le plus sont {jours_top} (J-1 = veille de la date de référence)."))

    ecart_naif = prix[-1] - dernier
    items.append(("⚖️", f"La <b>référence naïve</b> (« demain = aujourd'hui ») resterait à {usd(dernier)}. Au jour {len(prix)}, "
                        f"le GRU s'en écarte de <b>{usd(ecart_naif)}</b> "
                        f"({pct(ecart_naif / dernier, signe=True)})."))

    marge = (e["haut"][-1] - e["bas"][-1]) / 2
    origine = "l'erreur typique observée sur le jeu de test" if e["source_bande"] == "test" else "la volatilité récente"
    items.append(("↔️", f"<b>Incertitude :</b> au jour {len(prix)}, le cours pourrait raisonnablement se situer entre "
                        f"<b>{usd(e['bas'][-1])}</b> et <b>{usd(e['haut'][-1])}</b> (± {usd(marge)}, calculé à partir de "
                        f"{origine}). Plus l'horizon est lointain, plus la zone s'élargit."))

    if e["hors_plage"]:
        maximum = float(scaler.data_max_[0]) if hasattr(scaler, "data_max_") else None
        if meta.get("representation") == "ancre_log":
            # Modèle ancré : la sortie est un écart au dernier cours, pas un niveau à extrapoler.
            texte = (f"Le dernier cours ({usd(dernier)}) dépasse la plage de prix vue à l'entraînement"
                     + (f" (maximum {usd(maximum)})" if maximum else "")
                     + ". Le modèle ancré prédit un écart par rapport à ce dernier cours : "
                       "l'extrapolation de niveau est supprimée, mais l'entrée reste hors plage")
        else:
            texte = (f"Le dernier cours ({usd(dernier)}) sort de la plage de prix vue à l'entraînement"
                     + (f" (maximum {usd(maximum)})" if maximum else "") + ". Dans ce cas le modèle extrapole mal")
        biais = meta.get("biais_moyen_gru")
        if biais is not None:
            texte += f" ; sur le jeu de test, où les prix dépassaient aussi ce maximum, il a eu un biais moyen de {usd(biais)}"
        items.append(("⚠️", texte + ". Interprétez cette prévision avec une prudence particulière."))

    if e["erreurs"]:
        r = e["erreurs"]
        verdict = "meilleur" if r["mae"] < r["mae_naif"] else "moins bon"
        items.append(("🧪", f"<b>Rétrospective :</b> sur les {r['n']} jours déjà observés après cette date, l'erreur moyenne du GRU "
                            f"est de {usd(r['mae'])} contre {usd(r['mae_naif'])} pour la référence naïve : le GRU est "
                            f"<b>{verdict}</b> sur cette période."))
    items.append(("ℹ️", "L'importance des jours est calculée par gradient : c'est une indication de sensibilité du modèle, "
                        "pas une explication causale du marché."))
    return items


def verdict_modele(meta):
    """Phrase honnete comparant le GRU a la reference naive, a partir des metriques de test sauvegardees."""
    test = meta.get("test") or {}
    gru, naif = test.get("GRU"), test.get("Naif") or test.get("Naive")
    if not gru or not naif:
        return None
    rg, rn = gru.get("RMSE ($)"), naif.get("RMSE ($)")
    if rg is None or rn is None:
        return None
    gain = (rn - rg) / rn * 100              # positif = le GRU est meilleur
    if gain > 5:
        return f"Sur le jeu de test, le GRU bat la référence naïve (RMSE {usd(rg)} contre {usd(rn)})."
    if gain > 0.5:
        return (f"Sur le jeu de test, le GRU fait à peine mieux que la référence naïve "
                f"(RMSE {usd(rg)} contre {usd(rn)}) : écart négligeable.")
    if gain >= -0.5:
        return (f"Sur le jeu de test, le GRU est à égalité avec la référence naïve « demain = aujourd'hui » "
                f"(RMSE {usd(rg)} contre {usd(rn)}) : écart inférieur au bruit d'estimation.")
    plus = f"{abs(gain):.1f}".replace(".", ",")
    return (f"Sur le jeu de test, le GRU ne bat pas la référence naïve « demain = aujourd'hui » "
            f"(RMSE {usd(rg)} contre {usd(rn)}, soit {plus} % d'erreur en plus).")


# --------------------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------------------
def style_axes(ax):
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.spines["left"].set_color("#e2e8f0")
    ax.spines["bottom"].set_color("#e2e8f0")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(color="#eef2f7")
    ax.set_axisbelow(True)


def figure_prevision(e, jours_affiches=120):
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    dates_h = pd.to_datetime(e["dates_hist"])
    cours = np.array(e["cours_hist"])
    k = min(jours_affiches, len(dates_h))
    dates_p = pd.to_datetime(e["dates_prev"])
    prix = np.array(e["prix_prevus"])
    ax.plot(dates_h[-k:], cours[-k:], color="#0f172a", lw=1.8, label="Historique")
    ax.plot([dates_h[-1], *dates_p], [cours[-1], *prix], color=ACCENT, lw=2.4, marker="o", ms=3.5,
            label=f"Prévision GRU ({len(prix)} jours)")
    ax.fill_between(dates_p, e["bas"], e["haut"], color=ACCENT, alpha=0.13, label="Zone d'incertitude (± 1,96 × erreur)")
    ax.plot([dates_p[0], dates_p[-1]], [cours[-1], cours[-1]], color="#94a3b8", lw=1.5, ls="--",
            label="Référence naïve (dernier cours)")
    if e["realise"]:
        ax.plot(pd.to_datetime(e["realise_dates"]), e["realise"], color="#16a34a", lw=2.2, marker="s", ms=3.5,
                label="Cours réel observé")
    ax.axvline(dates_h[-1], color="#cbd5e1", ls=":", lw=1.4)
    ax.set_ylabel("Cours de clôture (USD)", color="#475569", fontsize=9.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def figure_saillance(e):
    s = np.array(e["saillance"])
    n = len(s)
    top = set(np.argsort(s)[::-1][:5].tolist())
    couleurs = [ACCENT if i in top else "#c7d2fe" for i in range(n)]
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.bar(range(n), s, color=couleurs, width=0.8)
    positions = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    ax.set_xticks(positions)
    ax.set_xticklabels([f"J-{n - p}" for p in positions])
    ax.set_ylabel("Importance relative", color="#475569", fontsize=9.5)
    ax.set_xlabel("Jour de la fenêtre d'entrée (J-1 = veille de la date de référence)", color="#475569", fontsize=9.5)
    style_axes(ax)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def figure_rmse_horizon(meta):
    rg = meta.get("rmse_par_horizon")
    if not rg:
        return None
    rn = meta.get("rmse_par_horizon_naif")
    jours = range(1, len(rg) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(jours, rg, "o-", color=ACCENT, lw=2.2, ms=4, label="GRU")
    if rn:
        ax.plot(jours, rn, "s--", color="#94a3b8", lw=1.8, ms=4, label="Référence naïve")
    ax.set_xlabel("Jour de prévision (1 = lendemain)", color="#475569", fontsize=9.5)
    ax.set_ylabel("RMSE sur le test (USD)", color="#475569", fontsize=9.5)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def figure_comparaison(entrees):
    palette = ["#4f46e5", "#06b6d4", "#f59e0b", "#ef4444", "#10b981", "#8b5cf6"]
    base = max(entrees, key=lambda e: len(e["dates_hist"]))
    dates_h = pd.to_datetime(base["dates_hist"])
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    k = min(200, len(dates_h))
    ax.plot(dates_h[-k:], np.array(base["cours_hist"])[-k:], color="#0f172a", lw=1.6, label="Historique")
    for i, e in enumerate(entrees):
        dp = pd.to_datetime(e["dates_prev"])
        ax.plot([pd.Timestamp(e["date_ref"]), *dp], [e["dernier_cours"], *e["prix_prevus"]], color=palette[i % len(palette)],
                lw=2, marker="o", ms=3, label=f"Prévision du {date_fr(e['date_ref'])}")
    ax.set_ylabel("Cours de clôture (USD)", color="#475569", fontsize=9.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    return fig


def afficher_figure(fig):
    if fig is not None:
        st.pyplot(fig)
        plt.close(fig)


# --------------------------------------------------------------------------------------
# Etat et navigation
# --------------------------------------------------------------------------------------
def charger_historique_gru():
    for fichier in [fichier_historique_gru(), BASE_DIR / "historique_gru.json"]:
        try:
            if fichier.exists():
                donnees = json.loads(fichier.read_text(encoding="utf-8"))
                return donnees if isinstance(donnees, list) else []
        except Exception:
            continue
    return []


def sauvegarder_historique_gru():
    try:
        fichier_historique_gru().write_text(
            json.dumps(st.session_state.gru_historique, ensure_ascii=False), encoding="utf-8")
        if "gru_erreur_stockage" in st.session_state:
            del st.session_state["gru_erreur_stockage"]
    except Exception as e:
        try:
            st.session_state["gru_erreur_stockage"] = str(e)
        except Exception:
            pass


def effacer_historique_gru_disque():
    for fichier in [fichier_historique_gru(), BASE_DIR / "historique_gru.json"]:
        try:
            if fichier.exists():
                fichier.unlink()
        except Exception:
            pass


def initialiser_etat():
    defauts = {"gru_page": "accueil", "gru_historique": charger_historique_gru(), "gru_dernier": None}
    for cle, valeur in defauts.items():
        if cle not in st.session_state:
            st.session_state[cle] = valeur
    if st.session_state.gru_dernier is None and st.session_state.gru_historique:
        st.session_state.gru_dernier = st.session_state.gru_historique[0]["id"]


def aller(page):
    st.session_state.gru_page = page


def vider_historique():
    effacer_historique_gru_disque()
    st.session_state.gru_historique = []
    st.session_state.gru_dernier = None


def afficher_entete(retour_accueil):
    colonne_titre, colonne_retour = st.columns([5, 1.4])
    with colonne_titre:
        st.markdown(html("""
            <div class="entete-module">
              <div class="entete-icone">📈</div>
              <div>
                <div class="entete-titre">Module 2 · Prévision du cours de Bank of America</div>
                <div class="entete-sous">Série temporelle sur 20 jours de bourse avec un réseau GRU</div>
              </div>
            </div>"""), unsafe_allow_html=True)
    with colonne_retour:
        st.button("Accueil plateforme", icon=":material/arrow_back:", key="gru_retour_plateforme",
                  on_click=retour_accueil, width="stretch")


def afficher_navigation():
    """Navigation du module. L'onglet « Résultat » apparaît dès qu'une prévision existe."""
    pages = [("accueil", ":material/home: Accueil"), ("prediction", ":material/bolt: Prévision")]
    if st.session_state.gru_dernier:
        pages.append(("resultat", ":material/analytics: Résultat"))
    pages.append(("historique", ":material/history: Historique"))

    colonnes = st.columns(len(pages))
    for (cle, libelle), colonne in zip(pages, colonnes):
        with colonne:
            st.button(libelle, key=f"gru_nav_{cle}", on_click=aller, args=(cle,),
                      width="stretch", type="primary" if st.session_state.gru_page == cle else "secondary")


# --------------------------------------------------------------------------------------
# Affichage d'un resultat (utilise par la page Prediction et par l'Historique)
# --------------------------------------------------------------------------------------
def afficher_resultat(e, meta, scaler, cle):
    prix = np.array(e["prix_prevus"])
    dernier = e["dernier_cours"]
    variation = prix[-1] / dernier - 1
    couleur_var = "#16a34a" if variation > 0 else "#dc2626" if variation < 0 else "#64748b"
    cartes = [("Dernier cours connu", usd(dernier), f"clôture du {date_fr(e['date_ref'])}", "#0f172a"),
              (f"Prévision à {len(prix)} jours", usd(prix[-1]), f"vers le {date_fr(e['dates_prev'][-1])}", ACCENT),
              ("Variation attendue", pct(variation, signe=True), qualifier_variation(variation), couleur_var),
              ("Zone d'incertitude", f"{usd(e['bas'][-1], 1)} → {usd(e['haut'][-1], 1)}", f"au jour {len(prix)}", "#0f172a")]
    colonnes = st.columns(4)
    for colonne, (titre, valeur, sous, couleur) in zip(colonnes, cartes):
        with colonne:
            st.markdown(html(f"""
                <div class="kpi"><div class="kpi-titre">{titre}</div>
                <div class="kpi-valeur" style="color:{couleur}">{valeur}</div>
                <div class="kpi-sous">{sous}</div></div>"""), unsafe_allow_html=True)

    if e["hors_plage"]:
        st.markdown('<div class="alerte">⚠️ Le dernier cours est <b>hors de la plage vue à l\'entraînement</b> : '
                    'le modèle ancré limite le risque d\'extrapolation de niveau, sans le supprimer pour l\'entrée. '
                    'Lisez l\'onglet « Pourquoi cette prévision ? ».</div>',
                    unsafe_allow_html=True)

    onglet_1, onglet_2, onglet_3 = st.tabs([
        ":material/show_chart: Prévision",
        ":material/psychology: Pourquoi cette prévision ?",
        ":material/verified: Fiabilité du modèle",
    ])
    with onglet_1:
        jours = st.slider("Jours d'historique affichés", 30, min(250, len(e["dates_hist"])), min(120, len(e["dates_hist"])),
                          key=f"gru_jours_{cle}")
        afficher_figure(figure_prevision(e, jours))
        tableau = pd.DataFrame({"Date": [date_fr(d) for d in e["dates_prev"]], "Jour": range(1, len(prix) + 1),
                                "Prévision ($)": np.round(prix, 2), "Borne basse ($)": np.round(e["bas"], 2),
                                "Borne haute ($)": np.round(e["haut"], 2)})
        if e["realise"]:
            reel = np.full(len(prix), np.nan)
            reel[:len(e["realise"])] = e["realise"]
            tableau["Cours réel ($)"] = np.round(reel, 2)
        with st.expander("Voir le détail jour par jour"):
            st.dataframe(tableau.set_index("Date"))
    with onglet_2:
        lignes = construire_explication(e, meta, scaler)
        puces = "".join(f'<div class="explication-ligne"><span class="explication-icone">{i}</span><span>{t}</span></div>'
                        for i, t in lignes)
        st.markdown(f'<div class="carte">{puces}</div>', unsafe_allow_html=True)
        st.markdown('<div class="titre-section">Quels jours passés influencent la prévision ?</div>', unsafe_allow_html=True)
        afficher_figure(figure_saillance(e))
    with onglet_3:
        verdict = verdict_modele(meta)
        if verdict:
            st.markdown(f'<div class="carte"><b>Verdict honnête :</b> {verdict}</div>', unsafe_allow_html=True)
        test = meta.get("test")
        if test:
            st.dataframe(pd.DataFrame(test).T.round(3))
        else:
            st.info("Les métriques de test ne sont pas disponibles (fichier meta_bac.json absent).")
        afficher_figure(figure_rmse_horizon(meta))
        if e["erreurs"]:
            r = e["erreurs"]
            st.markdown(html(f"""
                <div class="carte"><b>Rétrospective sur cette prévision ({r['n']} jours observés)</b>
                <ul class="liste"><li>GRU : MAE {usd(r['mae'])} · RMSE {usd(r['rmse'])} · MAPE {pct(r['mape'])}</li>
                <li>Référence naïve : MAE {usd(r['mae_naif'])} · RMSE {usd(r['rmse_naif'])}</li></ul></div>"""),
                unsafe_allow_html=True)
        st.markdown(html("""
            <div class="alerte alerte-douce">Un marché financier est très bruité et dépend de nombreux facteurs absents de
            l'historique des prix. Ce résultat est une <b>estimation statistique</b>, ni une garantie ni un conseil
            d'investissement.</div>"""), unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_accueil(meta):
    horizon = (meta or {}).get("horizon", 20)
    fenetre = (meta or {}).get("window", 60)
    st.markdown(html(f"""
        <div class="bandeau">
          <h2>Où ira le cours de Bank of America dans {horizon} jours de bourse ?</h2>
          <p>Ce module utilise un réseau de neurones récurrent <b>GRU</b> pour estimer l'évolution du cours de clôture de
          <b>Bank of America (BAC)</b> à partir de son historique récent, avec une zone d'incertitude et une explication.</p>
        </div>"""), unsafe_allow_html=True)

    colonnes = st.columns(3)
    cartes = [("📥", "Entrée", f"Les <b>{fenetre} derniers cours de clôture</b> (récupérés automatiquement, importés en CSV "
                              "ou saisis à la main)."),
              ("🧠", "Modèle", "Un <b>GRU</b> (Gated Recurrent Unit) entraîné avec PyTorch sur l'historique de BAC depuis 2010."),
              ("📤", "Sortie", f"Les <b>{horizon} prochains cours de clôture</b>, une zone d'incertitude et des graphiques "
                              "explicatifs.")]
    for colonne, (icone, titre, texte) in zip(colonnes, cartes):
        with colonne:
            st.markdown(html(f"""
                <div class="carte carte-info"><div class="info-icone">{icone}</div>
                <div class="info-titre">{titre}</div><div class="info-texte">{texte}</div></div>"""), unsafe_allow_html=True)

    st.markdown('<div class="titre-section">Comment ça marche ?</div>', unsafe_allow_html=True)
    etapes = [("1", "Choisissez la source", "Yahoo Finance (automatique), un fichier CSV ou une saisie manuelle."),
              ("2", "Lancez la prévision", "Le GRU lit la fenêtre de cours et estime les jours suivants."),
              ("3", "Lisez le résultat", "Courbe, valeurs jour par jour et zone d'incertitude."),
              ("4", "Comprenez", "Un texte et des graphiques expliquent la prévision et la fiabilité.")]
    colonnes = st.columns(4)
    for colonne, (numero, titre, texte) in zip(colonnes, etapes):
        with colonne:
            st.markdown(html(f"""
                <div class="carte etape-carte"><div class="etape-numero">{numero}</div>
                <div class="etape-titre">{titre}</div><div class="etape-texte">{texte}</div></div>"""), unsafe_allow_html=True)

    gauche, droite = st.columns(2)
    with gauche:
        st.markdown('<div class="titre-section">Ce que fait l\'application</div>', unsafe_allow_html=True)
        st.markdown(html("""
            <div class="carte"><ul class="liste">
              <li>Prévision multi-jours avec <b>zone d'incertitude</b> qui s'élargit avec l'horizon.</li>
              <li><b>Mode rétrospective</b> : choisissez une date passée et comparez avec les cours réellement observés.</li>
              <li><b>Historique</b> de toutes vos prévisions, avec comparaison entre dates.</li>
            </ul></div>"""), unsafe_allow_html=True)
    with droite:
        st.markdown('<div class="titre-section">Limites à connaître</div>', unsafe_allow_html=True)
        verdict = verdict_modele(meta or {})
        verdict_html = f"<li>{esc(verdict)}</li>" if verdict else ""
        st.markdown(html(f"""
            <div class="carte"><ul class="liste">
              {verdict_html}
              <li>Le marché dépend de nombreux facteurs absents de l'historique des prix : résultat = <b>estimation</b>,
              pas un conseil d'investissement.</li>
              <li>Plus l'horizon est lointain, plus l'incertitude augmente.</li>
            </ul></div>"""), unsafe_allow_html=True)

    with st.container(horizontal_alignment="center"):
        st.button("Faire une prévision", icon=":material/arrow_forward:", key="gru_start",
                  type="primary", width="content", on_click=aller, args=("prediction",))


def page_prediction(modele, scaler, meta):
    fenetre = int(meta["window"])
    st.markdown(html("""
        <div class="bandeau bandeau-petit">
          <h2>Faire une prévision</h2>
          <p>Renseignez la source des données puis lancez la prévision. Le modèle prévoit toujours les 20 prochains jours de
          bourse à partir des 60 derniers cours.</p>
        </div>"""), unsafe_allow_html=True)

    mode = st.segmented_control("Source des données", MODES, default=MODES[0], key="gru_mode", width="stretch")
    connu = apres = None
    source = mode
    pret = True

    if mode == MODES[0]:
        st.caption("Action : Bank of America (BAC). Choisissez une date passée pour comparer avec les cours réellement "
                   "observés ensuite (rétrospective). Si la séance du jour n'est pas terminée, le dernier cours est provisoire.")
        date_ref = st.date_input("Date de référence (dernière séance connue)", value=date.today(), min_value=date(2012, 1, 1),
                                 max_value=date.today(), key="gru_date_ref")
    elif mode == MODES[1]:
        fichier = st.file_uploader("Fichier CSV (colonnes Date et Close, au moins 60 lignes)", type=["csv", "txt"],
                                   key="gru_csv")
        pret = fichier is not None
    else:
        derniere = st.date_input("Date du dernier cours saisi", value=date.today(), max_value=date.today(), key="gru_date_manuelle")
        texte = st.text_area("Cours de clôture (un par ligne, du plus ancien au plus récent, au moins 60 valeurs)",
                             height=180, key="gru_texte", placeholder="48.54\n47.90\n47.12\n…")
        pret = bool(texte.strip())

    st.caption("Le modèle est calibré sur BAC : d'autres actions ou des niveaux de prix très différents donnent des "
               "résultats peu fiables.")

    with st.container(horizontal_alignment="center"):
        lancer = st.button("Lancer la prévision", icon=":material/bolt:", key="gru_lancer", type="primary",
                           disabled=not pret, width="content")
    if lancer:
        try:
            with st.spinner("Calcul en cours…"):
                if mode == MODES[0]:
                    serie, source = charger_cours(date_ref.isoformat(), 45)
                    connu = serie[serie.index <= pd.Timestamp(date_ref)]
                    if connu.empty:
                        raise ValueError("Aucune donnée avant cette date.")
                    apres = serie[serie.index > connu.index[-1]]
                elif mode == MODES[1]:
                    df = pd.read_csv(io.BytesIO(fichier.getvalue()), sep=None, engine="python")
                    connu, source = extraire_serie(df), f"Fichier CSV : {fichier.name}"
                else:
                    connu, source = lire_saisie_manuelle(texte, derniere), "Saisie manuelle"
                entree = calculer_entree(modele, scaler, meta, connu, apres, source, mode)
            st.session_state.gru_historique.insert(0, entree)
            sauvegarder_historique_gru()
            st.session_state.gru_dernier = entree["id"]
            # Le résultat n'est plus affiché sous le formulaire : on ouvre sa page dédiée.
            st.session_state.gru_page = "resultat"
            relancer()
        except Exception as erreur:
            st.error(f"Impossible de calculer la prévision : {erreur}")

    if st.session_state.gru_dernier:
        st.caption("Une prévision est déjà disponible : ouvrez l'onglet « Résultat » pour la consulter.")


def page_resultat(modele, scaler, meta):
    """Page dédiée au résultat : on y arrive après avoir lancé une prévision."""
    identifiant = st.session_state.gru_dernier
    entree = entree_par_id(identifiant) if identifiant else None

    if entree is None:
        st.info("Aucune prévision à afficher pour le moment.")
        with st.container(horizontal_alignment="center"):
            st.button("Faire une prévision", icon=":material/bolt:", key="gru_res_vers_pred",
                      type="primary", width="content", on_click=aller, args=("prediction",))
        return

    st.success("Prévision terminée", icon=":material/check_circle:")
    st.markdown(html(f"""
        <div class="bandeau bandeau-petit">
          <h2>Votre prévision à {len(entree['prix_prevus'])} jours
            <span class="pastille">{esc(entree['source'])}</span></h2>
          <p>Dernière séance connue : {date_fr(entree['date_ref'])} · graphique, valeurs jour par jour,
          explication et fiabilité du modèle sont réunis sur cette page.</p>
        </div>"""), unsafe_allow_html=True)
    afficher_resultat(entree, meta, scaler, "resultat")

    with st.container(horizontal=True):
        st.button("Nouvelle prévision", icon=":material/add:", key="gru_res_nouvelle",
                  type="primary", on_click=aller, args=("prediction",))
        st.button("Voir l'historique", icon=":material/history:", key="gru_res_historique",
                  on_click=aller, args=("historique",))


def tableau_historique(historique):
    lignes = []
    for e in historique:
        prix = e["prix_prevus"]
        lignes.append({"Heure": e["horodatage"], "Source": e["source"], "Date de référence": date_fr(e["date_ref"]),
                       "Dernier cours ($)": round(e["dernier_cours"], 2), "Prévision finale ($)": round(prix[-1], 2),
                       "Variation (%)": round((prix[-1] / e["dernier_cours"] - 1) * 100, 2),
                       "Erreur MAE rétro ($)": round(e["erreurs"]["mae"], 2) if e["erreurs"] else None})
    return pd.DataFrame(lignes)


def page_historique(meta, scaler):
    historique = st.session_state.gru_historique
    if st.session_state.get("gru_erreur_stockage"):
        st.warning("La sauvegarde locale de l'historique a échoué : " + str(st.session_state.gru_erreur_stockage))
    st.markdown(html("""
        <div class="bandeau bandeau-petit">
          <h2>Historique des prévisions</h2>
          <p>Retrouvez toutes les prévisions réalisées, conservées même après rechargement de la page, leurs détails et leur comparaison.</p>
        </div>"""), unsafe_allow_html=True)
    if not historique:
        st.info("L'historique est vide. Faites une première prévision.")
        with st.container(horizontal_alignment="center"):
            st.button("Faire une prévision", icon=":material/bolt:", key="gru_hist_vers_pred",
                      type="primary", width="content", on_click=aller, args=("prediction",))
        return

    m1, m2, m3 = st.columns(3, border=True)
    m1.metric("Prévisions réalisées", len(historique))
    m2.metric("Dernière date de référence", date_fr(historique[0]["date_ref"]))
    retro = [e["erreurs"]["mae"] for e in historique if e["erreurs"]]
    m3.metric("MAE moyenne en rétrospective", usd(float(np.mean(retro))) if retro else "—")

    st.markdown('<div class="titre-section">Toutes les prévisions</div>', unsafe_allow_html=True)
    st.dataframe(tableau_historique(historique))

    st.markdown('<div class="titre-section">Comparer plusieurs prévisions</div>', unsafe_allow_html=True)
    options = {e["id"]: f"{date_fr(e['date_ref'])} — {e['source']} ({e['horodatage']})" for e in historique}
    choix = st.multiselect("Prévisions à superposer", list(options), default=list(options)[:4],
                           format_func=lambda i: options[i], key="gru_comparaison")
    if choix:
        afficher_figure(figure_comparaison([entree_par_id(i) for i in choix][:6]))

    st.markdown('<div class="titre-section">Détail d\'une prévision</div>', unsafe_allow_html=True)
    identifiant = st.selectbox("Choisissez une prévision", list(options), format_func=lambda i: options[i], key="gru_detail_select")
    detail = entree_par_id(identifiant)
    if detail is not None:
        afficher_resultat(detail, meta, scaler, "historique")

    export = pd.DataFrame([{"id": e["id"], "date_reference": e["date_ref"], "source": e["source"], "date_cible": d,
                            "jour": i + 1, "prevision": p, "borne_basse": b, "borne_haute": h}
                           for e in historique for i, (d, p, b, h) in enumerate(zip(e["dates_prev"], e["prix_prevus"], e["bas"], e["haut"]))])
    a, b = st.columns(2)
    with a:
        st.download_button("Exporter l'historique (CSV)", icon=":material/download:",
                           data=export.to_csv(index=False).encode("utf-8"),
                           file_name="historique_previsions_bac.csv", mime="text/csv", key="gru_export", width="stretch")
    with b:
        st.button("Vider l'historique", icon=":material/delete:", key="gru_vider",
                  on_click=vider_historique, width="stretch")


# --------------------------------------------------------------------------------------
# Point d'entree du module
# --------------------------------------------------------------------------------------
def afficher(retour_accueil):
    charger_css("style_gru.css")
    initialiser_etat()
    afficher_entete(retour_accueil)
    afficher_navigation()

    modele = scaler = meta = erreur = None
    try:
        modele, scaler, meta = charger_artefacts()
    except Exception as e:
        erreur = e

    page = st.session_state.gru_page
    if erreur is not None and page != "accueil":
        st.error(f"Le modèle n'a pas pu être chargé. {erreur}")
        st.markdown(html("""
            <div class="carte"><b>Fichiers attendus</b> (créés par la cellule de sauvegarde du notebook GRU) :
            <ul class="liste"><li><code>gru_bac.pt</code></li><li><code>scaler_bac.joblib</code></li>
            <li><code>meta_bac.json</code> (recommandé)</li><li><code>BAC_historique.csv</code> (secours hors-ligne)</li></ul>
            <p>Placez-les à côté de <code>app.py</code> ou dans le dossier <code>artefacts_gru</code>.</p></div>"""),
            unsafe_allow_html=True)
        return

    if page == "accueil":
        page_accueil(meta)
    elif page == "prediction":
        page_prediction(modele, scaler, meta)
    elif page == "resultat":
        page_resultat(modele, scaler, meta)
    elif page == "historique":
        page_historique(meta, scaler)
