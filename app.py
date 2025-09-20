import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('extra_trees_credit_model.pkl')

# Load encoders
encoders = {col: joblib.load(f'{col}_encoder.pkl') for col in ['Sex', 'Housing', 'Saving accounts', 'Checking account']}

st.title('Credit Risk Prediction')
st.write('Enter the details of the applicant to predict credit risk.')

age = st.number_input('Age', min_value=18, max_value=100, value=30)
sex = st.selectbox('Sex', ['male', 'female'])
job = st.number_input('Job (0-3)', min_value=0, max_value=3, value=1)
housing = st.selectbox('Housing', ['own', 'free', 'rent'])
saving_accounts = st.selectbox('Saving accounts', ['little', 'moderate', 'rich', 'quite rich'])
checking_account = st.selectbox('Checking account', ['little', 'moderate', 'rich'])
credit_amount = st.number_input('Credit amount', min_value=100.0, max_value=100000.0, value=5000.0)
duration = st.number_input('Duration (in months)', min_value=1, max_value=72, value=12)

input_df = pd.DataFrame({
    'Age': [age],
    'Sex': [encoders['Sex'].transform([str(sex)])[0]],
    'Job': [job],
    'Housing': [encoders['Housing'].transform([str(housing)])[0]],
    'Saving accounts': [encoders['Saving accounts'].transform([str(saving_accounts)])[0]],
    'Checking account': [encoders['Checking account'].transform([str(checking_account)])[0]],
    'Credit amount': [credit_amount],
    'Duration': [duration]
})

if st.button('Predict Risk'):
    prediction = model.predict(input_df)
    risk = 'Good' if prediction[0] == 1 else 'Bad'
    st.write(f'The predicted credit risk is: **{risk}**')