"""Rebuild the arena from verified UNSW partitions. No deployment weights are changed."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from threadpoolctl import threadpool_limits
from run_extended import read_frame, PARTS
from run_experiments import metrics, choose_threshold
import services as api

def run():
    train = read_frame(api.DATA, PARTS[0])
    a, b = train_test_split(train, test_size=.2, stratify=train.label, random_state=42)
    x, v = [f[list(api.EXTENDED_FEATURES)].to_numpy(float) for f in (a,b)]
    _, cut, vqc = api._network_predictor(api.EXTENDED_FEATURES, 'balanced')
    candidates = {'VQC': (vqc, cut)}
    for name, estimator in [
        ('Random forest', RandomForestClassifier(n_estimators=48,max_depth=16,random_state=42)),
        ('Linear SVM', make_pipeline(StandardScaler(),LinearSVC(random_state=42))),
        ('Neural net', make_pipeline(StandardScaler(),MLPClassifier((32,16),early_stopping=True,random_state=42)))]:
        estimator.fit(x,a.label)
        predict = estimator.decision_function if name=='Linear SVM' else lambda rows,m=estimator:m.predict_proba(rows)[:,1]
        candidates[name] = predict, choose_threshold(b.label.to_numpy(),predict(v))
    test = read_frame(api.DATA, PARTS[1])
    z,y = test[list(api.EXTENDED_FEATURES)].to_numpy(float),test.label.to_numpy()
    report = {}
    for name,(predict,c) in candidates.items():
        p = predict(z)
        times=[]
        for _ in range(9):
            start=perf_counter()
            predict(z[:512])
            times.append((perf_counter()-start)*1000)
        f,t,_=roc_curve(y,p)
        idx=np.unique(np.linspace(0,len(f)-1,min(400,len(f))).astype(int))
        report[name]=dict(**metrics(y,p,c),threshold=c,auc=roc_auc_score(y,p),ms=float(np.median(times)),
                          roc=np.column_stack((f[idx],t[idx])).round(5).tolist())
        print(name,report[name]['accuracy'],flush=True)
    Path('soc/arena.json').write_text(json.dumps(report,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
