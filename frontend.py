import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import pairwise_distances_argmin_min

# Load model and scaler
with open('acmodel.pkl', 'rb') as file:
    acmodel = pickle.load(file)
with open('scaler.pkl', 'rb') as file:
    obj = pickle.load(file)

# Cluster descriptions
d = {
    0: 'Average income with low spending',
    1: 'Low income with average spending',
    2: 'High income with low spending',
    3: 'High income with high spending',
}

# Load datasets
df_str = pd.read_csv('dataset.csv')
df_sc = pd.read_csv('original_df.csv')

# Page config
st.set_page_config(page_title='Customer Segmentation', page_icon='👥', layout='centered')
st.header('👥 Customer Segmentation App')
st.write("This app predicts which customer segment you belong to based on your demographics and spending behavior.")

# User input section
with st.container(border=True):
    with st.form(key="customer_form"):
        c1, c2 = st.columns(2)
        gen = c1.radio('Gender:', options=df_str['Gender'].unique())
        age = c2.slider('Age:', min_value=0, max_value=100)
        Annual_Income = c1.number_input('Annual Income:')
        spending_Score = c2.slider('Spending Score:', min_value=0, max_value=100)

        submit_btn = st.form_submit_button(label="Submit")

    if submit_btn:
        gender = list(df_str['Gender'].unique())
        gender.sort()

        in_val = [[gender.index(gen), age, Annual_Income, spending_Score]]
        in_val = obj.transform(in_val)

        df_new = pd.DataFrame(in_val, columns=['Gender', 'Age', 'Annual_Income', 'Spending_Score'])

        if 'Unnamed: 0' in df_sc.columns:
            df_sc = df_sc.drop(columns=['Unnamed: 0'], axis=1)

        new, _ = pairwise_distances_argmin_min(df_new, df_sc)
        labels = acmodel.labels_[new]

        # Display result in a styled way
        st.success(f"🎯 Prediction: **{d[labels[0]]}**")
