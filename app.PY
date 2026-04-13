import streamlit as st
import joblib

# Charger le cerveau
model = joblib.load('modele_mental.pkl')
le_sleep = joblib.load('le_sleep.pkl')
le_lonely = joblib.load('le_lonely.pkl')
le_target = joblib.load('le_target.pkl')

st.title("Mon Prédicteur de Santé Mentale")

# Créer les questions sur la page
v_sleep = st.selectbox("Qualité de votre sommeil :", le_sleep.classes_)
v_lonely = st.selectbox("Vous sentez-vous seul(e) ?", le_lonely.classes_)

if st.button("Analyser mon état"):
    # Convertir les réponses en chiffres
    input_sleep = le_sleep.transform([v_sleep])[0]
    input_lonely = le_lonely.transform([v_lonely])[0]
    
    # Faire la prédiction
    resultat_chiffre = model.predict([[input_sleep, input_lonely]])
    resultat_texte = le_target.inverse_transform(resultat_chiffre)[0]
    
    if resultat_texte == "Yes":
        st.error("Attention : Des signes de dépression sont probables.")
    else:
        st.success("Tout semble aller bien !")