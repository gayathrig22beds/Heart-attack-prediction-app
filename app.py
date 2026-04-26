import pickle
import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# load model
model=pickle.load(open('rf_model.pkl','rb'))
#title
st.title('Heart attack risk classification app')
# input variabled
# age RstingBP Cholestrol FastingBS maxHR oldpeak
Age=st.number_input('Age',min_value=20,max_value=100,value=25)
RestingBP=st.number_input('RestingBP',min_value=1,max_value=300,value=100)
Cholesterol=st.number_input('Cholesterol',min_value=0,max_value=600,value=100)
MaxHR=st.number_input('MaxHR',min_value=60,max_value=600,value=150)
Oldpeak=st.number_input('Oldpeak',min_value=-3,max_value=10,value=2)
FastingBS=st.number_input('FastingBS',min_value=0,max_value=1,value=0)
Gender=st.selectbox('Gender',('M','F'))
ChestPainType=st.selectbox('ChestPainType',('ATA','NAP','ASY','TA'))
RestingECG=st.selectbox('RestingECG',('Normal','ST','LVH'))
ExerciseAngina=st.selectbox('ExerciseAngina',('Y','N'))
ST_Slope=st.selectbox('ST_Slope',('Up','Flat','Down'))


# encoding
#Excerise_angina # Label encoder
Excerise_Angina=1 if ExerciseAngina=='Y' else 0
#sex
Sex_F=1 if Gender=='F' else 0
Sex_M=1 if Gender=='M' else 0
#ChestPainType
ChestPainType_dict={'TA':0,'ATA':1,'NAP':2,'ASY':3}
ChestPainType=ChestPainType_dict[ChestPainType]
# RestingECG
RestingECG_dict={'Normal':0,'LVH':1,'ST':2}
RestingECG=RestingECG_dict[RestingECG]
#St_slope
ST_Slope_dict={'Down':0,'Up':1,'Flat':2}
ST_Slope=ST_Slope_dict[ST_Slope]

# create df
input_features=pd.DataFrame({
   'Age':[Age],'RestingBP':[RestingBP],'Cholesterol':[Cholesterol],'FastingBS':[FastingBS],
   'MaxHR':[MaxHR],'Oldpeak':[Oldpeak],
   'Excercise_Angina':[Excerise_Angina],'Sex_F':[Sex_F],'Sex_M':[Sex_M],
    'Chest_PainType':[ChestPainType],'Resting_ECG':[RestingECG],'st_Slope':[ST_Slope]
})

#scaling
scaler=StandardScaler()
input_features[['Age','RestingBP','Cholesterol','MaxHR']]=scaler.fit_transform(input_features[['Age','RestingBP','Cholesterol','MaxHR']])
if st.button('Predict'):
  prediction=model.predict(input_features)
  if prediction==1:
    st.error('Heart attack risk is high')
  else:
    st.success('Heart attack risk is low')