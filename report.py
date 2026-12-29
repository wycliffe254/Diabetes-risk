import pandas as pd
from docx import Document
from docx.shared import Inches
R=pd.read_pickle('results.pkl'); D=Document()
H=lambda t,l=1:D.add_heading(t,l); P=D.add_paragraph
def B(*x):
    for i in x: D.add_paragraph(i,style='List Bullet')
def T(df,index=True,n=25):
    df=df.head(n); df=df.reset_index() if index else df
    t=D.add_table(rows=1,cols=df.shape[1]); t.style='Light Grid Accent 1'
    for i,c in enumerate(df.columns): t.rows[0].cells[i].text=str(c)
    for r in df.itertuples(index=False):
        for c,v in zip(t.add_row().cells,r): c.text=f'{v:.4g}' if isinstance(v,float) else str(v)
def F(n,why,found,odd,w=5.5):
    D.add_picture(f'fig/{n}.png',width=Inches(w)); B('Why this graph: '+why,'Finding: '+found,'Unusual: '+odd)
def p(v): return 'p < 0.001' if v<.001 else f'p = {v:.3f}'
k=R['kpi']; a=R['t1']; b=R['t2']; s=R['slr']; m=R['mlr']; full=R['ml']['With lab tests']; scr=R['ml']['Screening (no lab tests)']
D.add_heading('Diabetes Risk Case Study',0)
H('1. Executive Summary')
B(f"{k['diab_range_pct']:.1f}% of 2,000 patients have fasting sugar or HbA1c in the diabetic range, yet only {k['high_pct']:.1f}% are labelled High risk.",
f"{k['low_but_diab_pct']:.1f}% of Low-risk patients are in that range. 'Low risk' must not be read as 'no diabetes concern'.",
"High-risk share rises from 6.8% (underweight) and 11.8% (normal BMI) to 30.7% (obese), and from 5.3% (under 35) to 26.0% (55+).",
"Sedentary patients have higher fasting sugar than active ones, but activity is no longer significant for HbA1c once BMI and other factors are adjusted for. Weight may be part of the pathway.",
f"Without blood tests, models are weak (macro F1 {scr['table'].macro_f1.iloc[0]:.2f}) and cannot replace testing.")
H('2. Introduction'); P('This study examines demographic, lifestyle and clinical data for 2,000 patients to understand what is associated with diabetes risk and how well it can be predicted.')
H('3. Objectives'); B('Clean and describe the data.','Test hypotheses about glycaemic levels.','Explain HbA1c and fasting sugar with regression.','Classify risk level, with and without lab tests.','Deploy a dashboard.')
H('4. Methodology'); P('Python (pandas, SciPy, statsmodels, scikit-learn). Tests use alpha = 0.05. Models use a stratified 80/20 split; the best model is chosen by 5-fold cross-validated macro F1 on the training set. Forecasting is not possible: the data has one record per patient and no dates, so only cross-sectional prediction is done.')
H('5. Results'); H('5.1 Import and cleaning',2); P('Dimensions: 2,000 rows x 18 columns. Duplicate rows: 0. First and last three observations (first eight columns):'); T(R['head'],False); P('Variables, types and missing values:'); T(R['dtypes'])
B("Blank smoking (65), alcohol (507) and income (60) values were labelled 'Unknown'. With 25% of alcohol missing, filling with the mode would invent behaviour.",
"Range check: values are extreme in places (fasting sugar up to 400, systolic 80 to 180) but possible, so none were removed. 10 records with pulse pressure under 20 mmHg are flagged (bp_flag) for verification.",
"22% of diastolic readings are exactly 90, which suggests rounding or a data-generation artefact. Treat blood pressure findings with caution.")
P('Descriptive statistics:'); T(R['describe'])
H('5.2 Wrangling',2); B('New variables: bmi_category, age_group, lab_status (ADA thresholds, single reading, not a diagnosis), bp_flag.','Columns renamed: sbp, dbp, fbs, hba1c, waist, activity, family_history, sleep.',f"Selection, filter and sort: {len(R['select'])} patients are aged 45+, sedentary and have a family history. This is a priority outreach list; top ten by HbA1c:"); T(R['select'],False,10)
for c,t in R['groups'].items(): P(f'Summary by {c}:'); T(t)
P('Every step up in age and BMI group raises mean sugar and the High-risk share. Family history adds about 15 mg/dL of fasting sugar.')
H('5.3 Visual exploration',2)
F('hist','shows the shape of HbA1c against the 6.5% threshold (red).','Most patients are above the threshold.','Right skew (0.94) with a tail up to 12.4%.')
F('box','compares fasting sugar across risk levels.','Median sugar climbs clearly from Low to High.','Classes overlap, and there are high outliers.')
F('scatter','shows how the two lab measures relate.','Very strong linear link; risk colour follows the diagonal.','Spread widens at higher values.')
F('bar','compares risk mix by activity level.','High risk: Active 8.9%, Moderate 15.7%, Sedentary 20.2% (chi-square '+p(R['chi'][1])+').','An association only; it does not show cause.')
F('pie','shows class balance.','Low 59.9%, Moderate 25.3%, High 14.9%.','Imbalance means accuracy alone misleads.',4)
F('heatmap','screens numeric relationships.','Fasting sugar and HbA1c r = 0.91; BMI and waist r = 0.93.','Sleep and stress are only weakly related to sugar.')
F('pair','views several pairs and distributions at once.','Lab values separate the classes far better than age or BMI.','Right-skewed lab values.')
F('violin','shows the full age distribution per risk level.','High-risk patients are older (mean 49.8 v 42.0).','High risk also occurs in younger adults.')
H('5.4 Hypothesis testing',2); P('One-sample t-test. Objective: is mean HbA1c different from the 6.5% diabetes threshold? H0: mean = 6.5. H1: mean is not 6.5.')
B(f"Normality: Shapiro {p(a['shapiro_p'])}, not normal. With n = 2,000 the t-test is robust, and Wilcoxon agrees ({p(a['wilcoxon_p'])}).",f"Mean {a['mean']:.3f}, t({a['df']}) = {a['t']:.2f}, {p(a['p'])}, 95% CI for the mean [{a['lo']:.2f}, {a['hi']:.2f}].",'Decision: reject H0. The average patient is above the diabetic threshold.')
P('Independent-samples t-test. H0: mean fasting sugar is equal for Sedentary and Active patients. H1: it differs.')
B(f"Normality: Shapiro p < 0.001 in both groups; large samples and Mann-Whitney ({p(b['mannwhitney_p'])}) support the result. Levene {p(b['levene_p'])}: equal variances.",f"Means {b['m1']:.1f} (n={b['n1']}) v {b['m2']:.1f} (n={b['n2']}); t({b['df']:.0f}) = {b['t']:.2f}, {p(b['p'])}; difference 95% CI [{b['lo']:.1f}, {b['hi']:.1f}] mg/dL; Cohen's d = {b['cohen_d']:.2f}.",'Decision: reject H0. The gap is moderate and clinically worth attention.')
H('5.5 Simple linear regression: fasting sugar from HbA1c',2); D.add_picture('fig/slr.png',width=Inches(5))
c=s['coef']; P(f"fbs = {c.coef.iloc[0]:.1f} + {c.coef.iloc[1]:.1f} x hba1c. R² = {s['r2']:.3f}."); T(c); D.add_picture('fig/slr_res.png',width=Inches(6))
P(f"Each 1-point rise in HbA1c goes with about {c.coef.iloc[1]:.0f} mg/dL higher fasting sugar. Residuals are not normal and variance is not constant (Breusch-Pagan {p(s['bp_p'])}), so the intervals are approximate. Both variables measure blood sugar, so this shows agreement between tests, not cause.")
H('5.6 Multiple linear regression: HbA1c from non-lab factors',2)
P(f"Selection: fasting sugar is excluded because it nearly duplicates HbA1c. Waist is dropped because it overlaps with BMI (VIF {R['vif_all']['waist']} and {R['vif_all']['bmi']}; after removal the highest is {max(R['vif_final'].values())}). Equation: HbA1c = intercept + sum of coefficient x predictor, using the values below.")
T(m['coef']); P(f"Model summary: F = {m['F']:.1f}, {p(m['Fp'])}; R² = {m['r2']:.3f}, adjusted R² = {m['adj']:.3f}. Diagnostics: Breusch-Pagan {p(m['bp_p'])} (constant variance holds); Durbin-Watson {m['dw']:.2f} (independent); Jarque-Bera {p(m['jb_p'])} (residuals not normal). Robust (HC3) errors give the same conclusions.")
D.add_picture('fig/mlr_res.png',width=Inches(6))
B('Holding other factors fixed, family history adds 0.26 HbA1c points; 5 BMI units add 0.20; 10 years of age add 0.16; each stress point adds 0.05; each extra hour of sleep subtracts 0.04.','Activity and blood pressure are not significant after adjustment.','The model explains only 16% of variation. These factors matter but cannot estimate an individual HbA1c.')
H('5.7 Machine learning',2)
for n,r in R['ml'].items():
    P(f"{n}: best by cross-validation is {r['best']}. Always guessing Low gives {r['baseline']:.3f} accuracy."); T(r['table'])
    P('Test confusion matrix (rows actual, columns predicted):'); T(pd.DataFrame(r['cm'],index=['Low','Moderate','High'],columns=['Low','Moderate','High']))
B(f"With labs, Random Forest reaches {full['table'].loc['Random Forest','accuracy']:.1%} accuracy and finds 41 of 60 High-risk patients; the other 19 are predicted Moderate, none Low. Logistic Regression finds more (75%) and is nearly as good, and is easier to explain.",
"Without labs, Random Forest finds only 17 of 60 High-risk patients. Logistic Regression finds about half, so it is the better of the two if screening is the aim, but still not safe for ruling anyone out.",
"The risk label appears closely tied to lab values, so strong lab-based scores partly reflect how the label was defined.")
H('5.8 Deployment',2); P('A Streamlit dashboard (app.py) provides KPIs, group exploration, model comparison and a what-if risk estimate. Deploy by pushing the files to GitHub and selecting app.py on Streamlit Community Cloud.')
H('6. Conclusion'); P('Blood sugar in this sample is high overall, including among many patients labelled Low risk. Age, BMI and family history are consistent signals. Lifestyle data alone cannot reliably identify High-risk patients.')
H('7. Recommendations')
B("Arrange confirmatory testing for every Low-risk patient with diabetic-range results, starting with the highest values.","Ask the data owner how diabetes_risk was assigned before any clinical use.","Target weight and activity programmes at sedentary, overweight patients, and measure the effect rather than assume it.","Test sugar in people aged 45+ with family history, not only those with symptoms.","Make alcohol status a required field; collect follow-up dates so progression can be forecast.","Validate on an independent local population before use.")
H('Limitations'); P('Single snapshot, unknown data source and label definition, single lab readings, associations only.')
D.save('/mnt/user-data/outputs/Diabetes_Risk_Report.docx')
