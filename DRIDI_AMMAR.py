


#projet SR

import os
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Système de Recommandation", layout="wide")

fichier_final = "dataset_fusionne.csv"
fichier_notes = "user_ratings_65mov.csv"


### etape 1 ###

# 1) Creation de dataset fusionnee
def initialiser_dataset():
    ratings_df = pd.read_csv(fichier_notes)
    ratings_df["userId"] = ratings_df["userId"].astype(str)
    genres_df = pd.read_csv("movies_genres_65mov.csv")
    dataset = pd.merge( ratings_df , genres_df , on="title" , how="left")
    dataset.to_csv( fichier_final , index=False )

initialiser_dataset()

# Chargement des données actuelles et de la table des genres
df = pd.read_csv(fichier_final)
df["userId"] = df["userId"].astype(str)
genres_df = pd.read_csv("movies_genres_65mov.csv").drop_duplicates(subset=["title"])
liste_films = sorted(genres_df["title"].unique()) 

# print(liste_films)

### etape 2 ###

st.sidebar.title("Espace Utilisateur")

#inialisation de session
if "utilisateur_connecte" not in st.session_state:
    st.session_state["utilisateur_connecte"] = None

# choix de mode 
mode = st.sidebar.radio("Action :", ["Connexion", "Inscription"])


# extraire les users 
utilisateurs_existants = sorted(df["userId"].unique().tolist())

# mode connexion
if mode=="Connexion":
    user_id = st.sidebar.selectbox("Choisissez votre identifiant :", utilisateurs_existants)
    if st.sidebar.button("Se connecter"):
        st.session_state["utilisateur_connecte"] = user_id
        st.sidebar.success(f"Connecté en tant que {user_id}")
        
# mode inscreption
else :
    nouveau_id = st.sidebar.text_input("Entrez un nouvel identifiant ( ex: user_555 ) :")
    if st.sidebar.button("inscrire"):
        if nouveau_id.strip() == "":
            st.sidebar.error("Veuillez saisir un identifiant.")
        elif nouveau_id in utilisateurs_existants:
            st.sidebar.warning("Cet identifiant existe deja. Passez en mode Connexion.")
        else:
            st.session_state["utilisateur_connecte"] = nouveau_id.strip()
            st.sidebar.success(f"Compte {nouveau_id} créé ! Notez 3 films ci-dessous.")
     
     
#noter 3 film:       
if st.session_state["utilisateur_connecte"] is not None:
    
    user_actif = st.session_state["utilisateur_connecte"]
    st.sidebar.divider()
    st.sidebar.subheader(f"Noter 3 films ({user_actif})")

    film1 = st.sidebar.selectbox("film 1 :" , liste_films , index=0, key="f1")
    note1 = st.sidebar.slider("Note film 1 :" , 0.5, 5.0, 4.0 , 0.5, key="n1")

    film2 = st.sidebar.selectbox("film 2 :" , liste_films, index=1, key="f2")
    note2 = st.sidebar.slider("Note Film 2 :" , 0.5, 5.0, 3.5 , 0.5, key="n2")

    film3 = st.sidebar.selectbox("Film 3 :", liste_films, index=2, key="f3")
    note3 = st.sidebar.slider("note film 3 :", 0.5, 5.0, 4.5, 0.5, key="n3")
    
    
    # enregistrer les 3 note
    if st.sidebar.button("Enregistrer mes 3 notes"):
        if len({film1, film2, film3}) < 3:
            st.sidebar.error("Veuillez sélectionner 3 films différents.")
        else:
            nouvelles_lignes = pd.DataFrame([
                {"userId": user_actif, "rating": note1, "title": film1},
                {"userId": user_actif, "rating": note2, "title": film2},
                {"userId": user_actif, "rating": note3, "title": film3}
            ])
            # recuperation automatique des genres
            nouvelles_lignes = pd.merge(nouvelles_lignes, genres_df, on="title", how="left")

            # Sauvegarder dans le fichier source pour conserver les notes au rerun.
            ratings_df = pd.read_csv(fichier_notes)
            ratings_df["userId"] = ratings_df["userId"].astype(str)
            ratings_df = pd.concat(
                [ratings_df, nouvelles_lignes[["userId", "rating", "title"]]],
                ignore_index=True
            )
            ratings_df = ratings_df.drop_duplicates(subset=["userId", "title"], keep="last")
            ratings_df.to_csv(fichier_notes, index=False)
            st.sidebar.success("Notes enregistrées dans le dataset ")
            st.rerun()
            

##etape 3###

st.title("Application de Recommandation de Films")

#verefication de connexion par un user 
if st.session_state["utilisateur_connecte"] is None:
    st.info("Veuillez vous connecter ou vous inscrire dans le menu à gauche pour démarrer.")
    st.stop()

#obtention des notes de user connecte
user_actif = st.session_state["utilisateur_connecte"]
notes_user = df[df["userId"] == user_actif] 

#verifiier que l'user note 3 films
if len(notes_user)==0:
    st.warning("Vous n'avez pas encore noté de films. Ajoutez vos 3 notes dans le menu à gauche.")
    st.stop()        

st.write(f"### Profil actif : **{user_actif}** ({len(notes_user)} films évalués)")
st.dataframe(notes_user[["title", "rating"]], use_container_width=True)

# Préparation de la matrice user-Item
matrice_df = df.pivot( index="userId" , columns="title" , values="rating")
films_deja_vus = matrice_df.loc[user_actif].dropna().index.tolist()
films_non_vus = [f for f in matrice_df.columns if f not in films_deja_vus]
masque_valide = matrice_df.notnull()
vraies_notes = matrice_df.values[masque_valide]


# Fonction utilitaire pour extraire le Top 5 des films non vus  (entre:serie de film de prediction ---> sortie:top 5 sous forme de df )
def extraire_top5(serie_predictions):
    candidats = serie_predictions[films_non_vus].sort_values(ascending=False).head(5)
    return pd.DataFrame({"Film recommandé": candidats.index, "Score prédit": candidats.values.round(2)})

#initialisation de data structure pour stoke les resultats
resultats_top5 = {}
metriques = []





###  1  collaboratif memoire : user-based
mat_zero = matrice_df.fillna(0)
sim_users_arr = cosine_similarity(mat_zero)
np.fill_diagonal(sim_users_arr, 0)
sim_matrix = pd.DataFrame(sim_users_arr, index=matrice_df.index, columns=matrice_df.index)

# Prédiction matricielle User-Based pour calculer Top 5 et RMSE/MAE

somme_poids_u = np.dot(np.abs(sim_matrix.values) , masque_valide.values)  #denominateur
somme_poids_u[somme_poids_u == 0] = 1e-9  #pour eviter la division par 0
pred_user_based = pd.DataFrame(
    np.dot(sim_matrix.values , mat_zero.values) / somme_poids_u,  #calcul la formule math
    index=matrice_df.index,
    columns=matrice_df.columns
)

resultats_top5["User-Based (Mémoire)"] = extraire_top5(pred_user_based.loc[user_actif])
metriques.append({
    "Approche": "Collaboratif - User-Based",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_user_based.values[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_user_based.values[masque_valide]), 4)
})

###  2   collaboratif memoire : item-based

sim_items_arr = cosine_similarity(mat_zero.T)
np.fill_diagonal(sim_items_arr, 0)
sim_items = pd.DataFrame(sim_items_arr, index=matrice_df.columns, columns=matrice_df.columns)

somme_poids_i = masque_valide.values @ np.abs(sim_items.values)
somme_poids_i[somme_poids_i == 0] = 1e-9
pred_item_based = pd.DataFrame(
    (mat_zero.values @ sim_items.values) / somme_poids_i,
    index=matrice_df.index,
    columns=matrice_df.columns
)
resultats_top5["Item-Based (Mémoire)"] = extraire_top5(pred_item_based.loc[user_actif])
metriques.append({
    "Approche": "Collaboratif - Item-Based",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_item_based.values[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_item_based.values[masque_valide]), 4)
})


###   3  collaboratif model  : knn

knn = NearestNeighbors(n_neighbors=min(10, len(matrice_df)), metric="cosine")
knn.fit(mat_zero)
distances, indices = knn.kneighbors(mat_zero)

pred_knn_vals = np.zeros_like(mat_zero.values)
for i in range(len(matrice_df)):
    voisins = indices[i]
    poids = 1 - distances[i]
    notes_voisins = mat_zero.values[voisins]
    vus_voisins = masque_valide.values[voisins]
    denom = poids @ vus_voisins
    denom[denom == 0] = 1e-9
    pred_knn_vals[i] = (poids @ notes_voisins) / denom

pred_knn = pd.DataFrame(pred_knn_vals, index=matrice_df.index, columns=matrice_df.columns)
resultats_top5["KNN (Modèle)"] = extraire_top5(pred_knn.loc[user_actif])
metriques.append({
    "Approche": "Collaboratif - KNN",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_knn.values[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_knn.values[masque_valide]), 4)
})


###   4  collaboratif model  : NMF
moyennes_users = matrice_df.mean(axis=1)
mat_imputee_user = matrice_df.T.fillna(moyennes_users).T

nmf = NMF(n_components=20, init="random", max_iter=500, random_state=42)
W_nmf = nmf.fit_transform(mat_imputee_user)
H_nmf = nmf.components_
pred_nmf = pd.DataFrame(np.dot(W_nmf, H_nmf), index=matrice_df.index, columns=matrice_df.columns)

resultats_top5["NMF (Modèle)"] = extraire_top5(pred_nmf.loc[user_actif])
metriques.append({
    "Approche": "Collaboratif - NMF",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_nmf.values[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_nmf.values[masque_valide]), 4)
})

###   5  collaboratif model  : SVD

svd = TruncatedSVD(n_components=20, random_state=42)
W_svd = svd.fit_transform(mat_imputee_user)
H_svd = svd.components_
pred_svd = pd.DataFrame(np.dot(W_svd, H_svd), index=matrice_df.index, columns=matrice_df.columns)

resultats_top5["SVD (Modèle)"] = extraire_top5(pred_svd.loc[user_actif])
metriques.append({
    "Approche": "Collaboratif - SVD",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_svd.values[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_svd.values[masque_valide]), 4)
})


# 6  base sur le contenu (en utilisant le genre)

# Repérage du film le mieux noté par l'utilisateur
film_favori = notes_user.sort_values(by="rating", ascending=False).iloc[0]["title"]

# Encodage binaire (One-Hot) des genres de chaque film
genres_dummies = genres_df.set_index("title")["genres"].str.get_dummies(sep="|")
sim_contenu = pd.DataFrame(
    cosine_similarity(genres_dummies),
    index=genres_dummies.index,
    columns=genres_dummies.index
)

# Top 5 des film les plus similaire au film favori (en excluant le film favori lui-meme)
scores_contenu = sim_contenu[film_favori].drop(index=film_favori).sort_values(ascending=False).head(5)
top5_contenu = pd.DataFrame({
    "Film recommandé": scores_contenu.index,
    "Score de similarité (0 à 1)": scores_contenu.values.round(4)
})

# metriques pour le contenu (en ramenant la similarité sur l'échelle des notes 1-5)
sim_norm = sim_contenu.reindex(index=matrice_df.columns, columns=matrice_df.columns).fillna(0).to_numpy(copy=True)
np.fill_diagonal(sim_norm, 0)
denom_c = masque_valide.values @ np.abs(sim_norm)
denom_c[denom_c == 0] = 1e-9    #eviter la division sur zero
pred_contenu_notes = (mat_zero.values @ sim_norm) / denom_c

metriques.append({
    "Approche": "Basé sur le contenu (Genres)",
    "RMSE": round(np.sqrt(mean_squared_error(vraies_notes, pred_contenu_notes[masque_valide])), 4),
    "MAE": round(mean_absolute_error(vraies_notes, pred_contenu_notes[masque_valide]), 4)
})



#### etape 4 : affichage des resulatats avec streamlit:
st.divider()
onglet1, onglet2, onglet3 = st.tabs([
    "Recommandations Collaboratives",
    "Recommandation Basée sur le Contenu",
    "Comparaison des Métriques"
])

with onglet1:
    st.subheader("Top 5 par approche collaborative (trié par note prédite)")
    for nom_methode, tableau_top5 in resultats_top5.items():
        st.write(f"**{nom_methode}**")
        st.table(tableau_top5)

with onglet2:
    st.subheader("Top 5 basé sur le contenu (Genres)")
    st.info(f"Basé sur votre film le mieux noté : **{film_favori}**")
    st.table(top5_contenu)

with onglet3:
    st.subheader("Tableau récapitulatif des performances (RMSE et MAE)")
    df_metriques = pd.DataFrame(metriques)
    st.dataframe(df_metriques, use_container_width=True)
