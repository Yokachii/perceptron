import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------- Paramètres ----------------
FICHIER = "o3.csv"
LISSAGE = 200  # Fenêtre de moyenne glissante centrée (ex. 200 ou 500 sur 10k lignes ; 1 = brut)
REFERENCE = None  # Ex. 0.98 pour tracer une ligne horizontale ; None = aucune
YLIM = (0.2, 1.02)

# ---------------- Chargement et nettoyage ----------------
df = pd.read_csv(FICHIER, sep=";")
df.columns = [col.strip() for col in df.columns]

if "#EP" in df.columns:
    df = df[df["#EP"].astype(str).str.strip() == "#EP"]

df["Ep"] = pd.to_numeric(df["Ep"], errors="coerce")
df["Acc"] = pd.to_numeric(df["Acc"], errors="coerce")
df = df.dropna(subset=["Ep", "Acc"]).sort_values("Ep").reset_index(drop=True)

if df.empty:
    print("Aucune donnée valide trouvée.")
    raise SystemExit

# Lissage centré pour ne pas décaler la courbe dans le temps
df["acc_lisse"] = df["Acc"].rolling(window=LISSAGE, min_periods=1, center=True).mean()

# ---------------- Tracé ----------------
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(10, 5))

if LISSAGE > 1:
    # Courbe brute légère en arrière-plan pour garder le contexte
    ax.plot(df["Ep"], df["Acc"], color="steelblue", alpha=0.18, linewidth=0.8, label="Acc (brut)")

ax.plot(
    df["Ep"],
    df["acc_lisse"],
    color="#1f4e79",
    linewidth=2.0,
    label=f"Acc (lissage = {LISSAGE})",
)

if REFERENCE is not None:
    ax.axhline(REFERENCE, color="crimson", linestyle=":", linewidth=1.5, label=f"Réf ({REFERENCE})")

ax.set_title("Évolution de l'Accuracy par Époque")
ax.set_xlabel("Époque (Ep)")
ax.set_ylabel("Accuracy (Acc)")
ax.set_ylim(*YLIM)
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()
fig.tight_layout()

fig.savefig("courbe_acc_lissee.png", dpi=150, bbox_inches="tight")
plt.show()