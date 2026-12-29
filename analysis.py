import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns, statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,recall_score,confusion_matrix
import sys
raw=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'diabetes_risk_dataset.csv')
d=raw.copy()
cats=['smoking_status','alcohol_consumption','income_bracket']
d[cats]=d[cats].fillna('Unknown')
d['bp_flag']=(d.blood_pressure_systolic-d.blood_pressure_diastolic<20).astype(int)
d['bmi_category']=pd.cut(d.bmi,[0,18.5,25,30,99],right=False,labels=['Underweight','Normal','Overweight','Obese'])
d['age_group']=pd.cut(d.age,[0,35,45,55,99],right=False,labels=['<35','35-44','45-54','55+'])
d['lab_status']=np.select([(d.fasting_blood_sugar>=126)|(d.hba1c_level>=6.5),(d.fasting_blood_sugar>=100)|(d.hba1c_level>=5.7)],['Diabetic range','Prediabetic range'],'Normal range')
d=d.rename(columns={'blood_pressure_systolic':'sbp','blood_pressure_diastolic':'dbp','fasting_blood_sugar':'fbs','hba1c_level':'hba1c','waist_circumference_cm':'waist','physical_activity_level':'activity','family_history_diabetes':'family_history','hours_sleep_per_night':'sleep'})
d.to_csv('diabetes_cleaned.csv',index=False)
R={}
order=['Low','Moderate','High']
num=['age','bmi','waist','sleep','stress_level','fbs','hba1c','sbp','dbp']
R['describe']=d[num].describe().T[['mean','std','min','50%','max']].round(2)
R['skew']=d[num].skew().round(2)
R['head']=pd.concat([raw.head(3),raw.tail(3)]).iloc[:,:8]
R['dtypes']=pd.DataFrame({'type':raw.dtypes.astype(str),'missing':raw.isna().sum()})
R['select']=d.loc[(d.age>=45)&(d.family_history=='Yes')&(d.activity=='Sedentary'),['patient_id','age','bmi','fbs','hba1c','diabetes_risk']].sort_values('hba1c',ascending=False)
def summ(c): return d.groupby(c,observed=True).agg(n=('age','size'),mean_bmi=('bmi','mean'),mean_fbs=('fbs','mean'),mean_hba1c=('hba1c','mean'),high_risk_pct=('diabetes_risk',lambda s:100*(s=='High').mean())).round(2)
R['groups']={c:summ(c) for c in ['activity','age_group','bmi_category','family_history']}
def save(n): plt.tight_layout(); plt.savefig(f'fig/{n}.png',dpi=110); plt.close('all')
sns.set_theme(style='whitegrid')
sns.histplot(d.hba1c,kde=True); plt.axvline(6.5,c='r',ls='--'); save('hist')
sns.boxplot(d,x='diabetes_risk',y='fbs',order=order); save('box')
sns.scatterplot(d,x='hba1c',y='fbs',hue='diabetes_risk',hue_order=order,s=12); save('scatter')
(pd.crosstab(d.activity,d.diabetes_risk,normalize='index')[order]*100).plot.bar(stacked=True,rot=0); plt.ylabel('%'); save('bar')
d.diabetes_risk.value_counts()[order].plot.pie(autopct='%1.1f%%'); plt.ylabel(''); save('pie')
plt.figure(figsize=(8,6)); sns.heatmap(d[num].corr(),annot=True,fmt='.2f',cmap='RdBu_r',center=0); save('heatmap')
sns.pairplot(d[['age','bmi','fbs','hba1c','diabetes_risk']],hue='diabetes_risk',hue_order=order,plot_kws={'s':8}); save('pair')
sns.violinplot(d,x='diabetes_risk',y='age',order=order); save('violin')
# tests
t=stats.ttest_1samp(d.hba1c,6.5); ci=t.confidence_interval()
R['t1']=dict(mean=d.hba1c.mean(),t=t.statistic,df=t.df,p=t.pvalue,lo=ci.low,hi=ci.high,shapiro_p=stats.shapiro(d.hba1c).pvalue,wilcoxon_p=stats.wilcoxon(d.hba1c-6.5).pvalue)
a,b=d[d.activity=='Sedentary'].fbs,d[d.activity=='Active'].fbs
lev=stats.levene(a,b).pvalue; t=stats.ttest_ind(a,b,equal_var=lev>=.05); ci=t.confidence_interval()
R['t2']=dict(n1=len(a),n2=len(b),m1=a.mean(),m2=b.mean(),levene_p=lev,shapiro1=stats.shapiro(a).pvalue,shapiro2=stats.shapiro(b).pvalue,t=t.statistic,df=t.df,p=t.pvalue,lo=ci.low,hi=ci.high,cohen_d=(a.mean()-b.mean())/np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(len(a)+len(b)-2)),mannwhitney_p=stats.mannwhitneyu(a,b).pvalue)
# regression
s=smf.ols('fbs~hba1c',d).fit()
sns.regplot(d,x='hba1c',y='fbs',scatter_kws={'s':8},line_kws={'color':'r'}); save('slr')
def resid(m,n):
    f,ax=plt.subplots(1,2,figsize=(9,3.5)); ax[0].scatter(m.fittedvalues,m.resid,s=6); ax[0].axhline(0,c='r'); ax[0].set(xlabel='Fitted',ylabel='Residual'); sm.qqplot(m.resid,line='s',ax=ax[1],markersize=2); save(n)
resid(s,'slr_res')
def info(m): 
    return dict(r2=m.rsquared,adj=m.rsquared_adj,F=m.fvalue,Fp=m.f_pvalue,coef=pd.concat([m.params,m.conf_int(),m.pvalues],axis=1).set_axis(['coef','ci_low','ci_high','p'],axis=1).round(4),bp_p=het_breuschpagan(m.resid,m.model.exog)[1],dw=durbin_watson(m.resid),jb_p=stats.jarque_bera(m.resid).pvalue)
R['slr']=info(s)
def vifs(cols): 
    X=sm.add_constant(d[cols]); return {c:round(vif(X.values,i),2) for i,c in enumerate(X) if c!='const'}
R['vif_all']=vifs(['age','bmi','waist','sleep','stress_level','sbp','dbp'])
R['vif_final']=vifs(['age','bmi','sleep','stress_level','sbp','dbp'])
m=smf.ols('hba1c~age+bmi+sleep+stress_level+sbp+dbp+C(family_history)+C(activity)',d).fit()
resid(m,'mlr_res'); R['mlr']=info(m)
R['mlr_robust_p']=m.get_robustcov_results('HC3').pvalues.round(4).tolist()
# ML
y=d.diabetes_risk
full=d.drop(columns=['patient_id','diabetes_risk','lab_status','bmi_category','age_group','bp_flag'])
R['ml']={};fitted={}
models={'Logistic Regression':LogisticRegression(max_iter=3000,class_weight='balanced'),'Decision Tree':DecisionTreeClassifier(max_depth=5,class_weight='balanced',random_state=1),'Random Forest':RandomForestClassifier(300,min_samples_leaf=3,class_weight='balanced',random_state=1),'Gradient Boosting':GradientBoostingClassifier(random_state=1),'SVM':SVC(probability=True,class_weight='balanced',random_state=1),'KNN':KNeighborsClassifier(15)}
for name,X in [('With lab tests',full),('Screening (no lab tests)',full.drop(columns=['fbs','hba1c']))]:
    Xa,Xb,ya,yb=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    txt=[c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    rows={}
    for k,mod in models.items():
        p=make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),txt),remainder=StandardScaler()),mod)
        cv=cross_val_score(p,Xa,ya,cv=StratifiedKFold(5,shuffle=True,random_state=1),scoring='f1_macro').mean()
        p.fit(Xa,ya); pr=p.predict(Xb)
        rows[k]=dict(cv_f1=cv,accuracy=accuracy_score(yb,pr),macro_f1=f1_score(yb,pr,average='macro'),auc=roc_auc_score(yb,p.predict_proba(Xb),multi_class='ovr'),high_recall=recall_score(yb,pr,labels=['High'],average=None)[0])
        fitted[name,k]=p
    tab=pd.DataFrame(rows).T.sort_values('cv_f1',ascending=False).round(3); best=tab.index[0]
    R['ml'][name]=dict(table=tab,best=best,cm=confusion_matrix(yb,fitted[name,best].predict(Xb),labels=order),baseline=(yb=='Low').mean())
R['kpi']={'patients':len(d),'high_pct':100*(y=='High').mean(),'diab_range_pct':100*(d.lab_status=='Diabetic range').mean(),'low_but_diab_pct':100*(d[y=='Low'].lab_status=='Diabetic range').mean(),'sedentary_pct':100*(d.activity=='Sedentary').mean()}
R['chi']=stats.chi2_contingency(pd.crosstab(d.activity,y))[:3]
pd.to_pickle(R,'results.pkl')
for k,v in R.items():
    if k not in('head','dtypes','describe','select'): print('##',k,v)
print(len(R['select']), (d.dbp==90).mean(), d.bp_flag.sum())
