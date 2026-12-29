import pandas as pd, streamlit as st, plotly.express as px
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from pathlib import Path
st.set_page_config('Diabetes Risk',layout='wide')
ORDER=['Low','Moderate','High']
@st.cache_data
def load(): return pd.read_csv(Path(__file__).parent/'diabetes_cleaned.csv')
@st.cache_resource
def train(labs):
    d=load()
    cols=['age','bmi','waist','sbp','dbp','sleep','stress_level','family_history','activity']+(['fbs','hba1c'] if labs else [])
    a,b,ya,yb=train_test_split(d[cols],d.diabetes_risk,test_size=.2,stratify=d.diabetes_risk,random_state=42)
    txt=['family_history','activity']
    m=make_pipeline(make_column_transformer((OneHotEncoder(),txt),remainder=StandardScaler()),LogisticRegression(max_iter=3000,class_weight='balanced')).fit(a,ya)
    return m,cols,pd.DataFrame(classification_report(yb,m.predict(b),output_dict=True)).T.round(2)
d=load()
st.title('Diabetes Risk Dashboard')
g=st.sidebar.multiselect('Gender',sorted(d.gender.unique()),sorted(d.gender.unique()))
ages=st.sidebar.slider('Age',18,80,(18,80))
f=d[d.gender.isin(g)&d.age.between(*ages)]
if f.empty: st.warning('No patients match.'); st.stop()
low=f[f.diabetes_risk=='Low']
k=st.columns(4)
k[0].metric('Patients',len(f))
k[1].metric('High risk',f"{(f.diabetes_risk=='High').mean():.1%}")
k[2].metric('Diabetic-range labs',f"{(f.lab_status=='Diabetic range').mean():.1%}")
k[3].metric('Low risk but diabetic-range',f"{(low.lab_status=='Diabetic range').mean():.1%}" if len(low) else 'n/a')
t1,t2,t3=st.tabs(['Explore','Risk estimate','Follow-up list'])
with t1:
    by=st.selectbox('Compare risk by',['activity','bmi_category','age_group','family_history','diet_type','smoking_status'])
    x=(pd.crosstab(f[by],f.diabetes_risk,normalize='index')*100).reindex(columns=ORDER,fill_value=0)
    st.plotly_chart(px.bar(x,labels={'value':'% of group'}))
    st.plotly_chart(px.scatter(f,x='hba1c',y='fbs',color='diabetes_risk',category_orders={'diabetes_risk':ORDER}))
with t2:
    labs=st.toggle('I have lab results',True)
    m,cols,rep=train(labs)
    c=st.columns(3); row={}
    for i,n in enumerate(cols):
        with c[i%3]:
            if n in ['family_history','activity']: row[n]=st.selectbox(n,sorted(d[n].unique()))
            else: row[n]=st.number_input(n,float(d[n].min()),float(d[n].max()),float(d[n].median()))
    pr=pd.Series(m.predict_proba(pd.DataFrame([row]))[0],index=m.classes_)[ORDER]
    st.bar_chart(pr,sort=False)
    st.caption('Model scores from class-balanced logistic regression, not clinical probabilities. Not a diagnosis.')
    st.write('Hold-out performance'); st.dataframe(rep)
with t3:
    q=low[low.lab_status=='Diabetic range'].sort_values('hba1c',ascending=False)[['patient_id','age','bmi','fbs','hba1c']]
    st.write(f'{len(q)} Low-risk patients with diabetic-range results')
    st.dataframe(q,hide_index=True); st.download_button('Download CSV',q.to_csv(index=False),'follow_up.csv')
