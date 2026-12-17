import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
df = pd.read_excel('Dataset_20_Sels_Scientifique.xlsx')
print("Dataset chargé depuis Excel")
print("Lignes:", len(df), "Composés:", df['Sel'].nunique())
print(df.head())
print("Lignes:", len(df), "Composés:", df['Sel'].nunique())
# 2. PRETRAITEMENT - One-Hot Encoding
X = pd.get_dummies(df[['Temperature', 'Sel']], columns=['Sel'])
y = df['Solubilite']
colonnes = X.columns.tolist()
liste_sels = sorted(df['Sel'].unique())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. MODELE
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"R2 = {r2_score(y_test, y_pred):.2f}  MAE = {mean_absolute_error(y_test, y_pred):.2f}")

# Modèle final sur toutes les données pour les graphes
model_final = RandomForestRegressor(n_estimators=300, random_state=42)
model_final.fit(X, y)

def predire(sel_nom, temp_list):
    d = pd.DataFrame({'Temperature': temp_list, 'Sel': sel_nom})
    d = pd.get_dummies(d, columns=['Sel'])
    for c in colonnes:
        if c not in d.columns:
            d[c] = 0
    d = d[colonnes]
    return model_final.predict(d)

# 4. GRAPHE 1 : Vraie vs Prédite
plt.figure()
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--')
plt.xlabel('Solubilité réelle')
plt.ylabel('Solubilité prédite')
plt.title('Vraie vs Prédite - 20 composés')
plt.grid(True)
plt.show()

# 5. GRAPHE 2 : 10 + 10 - Points réels + Ligne prédite
for groupe, nom_fig in [(liste_sels[:10], 'graphes_1_10.png'), (liste_sels[10:], 'graphes_11_20.png')]:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    axes = axes.flatten()
    for i, sel in enumerate(groupe):
        ax = axes[i]
        vrai = df[df['Sel'] == sel]
        t_new = np.linspace(0, 100, 100)
        pred = predire(sel, t_new)
        ax.scatter(vrai['Temperature'], vrai['Solubilite'], color='black', marker='s', s=35, label='Réelle')
        ax.plot(t_new, pred, color='red', linestyle='--', label='Prédite')
        ax.set_title(sel, fontsize=14, fontweight='bold')
        ax.set_xlabel('Température (°C)')
        ax.set_ylabel('Solubilité')
        ax.grid(True)
        ax.legend(fontsize=8)
    plt.savefig(nom_fig, dpi=300, bbox_inches='tight')
    plt.show()

# 6. GRAPHE 3 : Moyenne par sel
moy = df.groupby('Sel')['Solubilite'].mean().sort_values()
plt.figure(figsize=(10, 7))
moy.plot(kind='barh', color='green')
plt.xlabel('Solubilité moyenne')
plt.title('Solubilité moyenne par composé - 20 sels')
plt.grid(True)
plt.show()
# ------------------------------------------------------------
# GRAPHE MAE : Erreur par sel - Le graphe que tu veux ajouter
# ------------------------------------------------------------
from sklearn.metrics import mean_absolute_error

# Kan-7esbo la prédiction 3la ga3 les données b model_final
df['Prediction'] = model_final.predict(X)

# Kan-7esbo l-erreur l-motla9a : | Réelle - Prédite |
df['Erreur'] = abs(df['Solubilite'] - df['Prediction'])

# Kan-7esbo MAE l-kol sel
mae_par_sel = df.groupby('Sel')['Erreur'].mean().sort_values(ascending=True)

print("\nMAE par sel :")
print(mae_par_sel)

# L-GRAPHE
plt.figure(figsize=(12, 7))
colors = ['green' if v < 5 else 'orange' if v < 15 else 'red' for v in mae_par_sel.values]
mae_par_sel.plot(kind='barh', color=colors)
plt.xlabel('MAE - Erreur Moyenne Absolue (g / 100g)')
plt.title('MAE par composé - Où le modèle se trompe le plus ?')
plt.grid(True, axis='x', alpha=0.5)

# Kan-zido l-valeur 3la kol barre
for i, v in enumerate(mae_par_sel.values):
    plt.text(v + 0.5, i, f"{v:.2f}", va='center', fontsize=10)

plt.tight_layout()
plt.savefig('graphe_MAE_par_sel.png', dpi=300, bbox_inches='tight')
plt.show()
# SAUVEGARDE EXCEL POUR LE PROF
df.to_excel('Dataset_20_Sels_Scientifique.xlsx', index=False)
print("Excel créé ! Regarde à côté du fichier .py")
# 7. INTERACTIF
print("\n--- Démonstration ---")
print("Écrire 'stop' pour arrêter")
while True:
    sel_input = input("\nEntrer le sel : ")
    if sel_input.lower() == 'stop':
        break
    if sel_input not in liste_sels:
        print("Sel non trouvé. Réessayer.")
        continue
    temp_input = float(input("Entrer la température (0-100) : "))
    prediction = predire(sel_input, [temp_input])[0]
    print(f"Pour {sel_input} à {temp_input}°C -> Solubilité prédite = {prediction:.2f}")
print("\nMerci ! Fin.")