# -*- coding: utf-8 -*-
"""Verifica que los modelos guardados reproducen el MAE de prueba y genera las figuras de resultados."""
import sys, os, pickle, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import entrenamiento_dengue as E
from entrenamiento_dengue import construir_variables, particionar, ventanas, predecir_lstm, LSTMDengue, a_casos, reconstruir, HORIZONTES
ap=argparse.ArgumentParser(); ap.add_argument('--salida',default='resultados'); A=ap.parse_args()
RUN=A.salida; O=RUN+'/fig/'; os.makedirs(O,exist_ok=True)
nombre=lambda d: d.title()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25})
C1,C2,C3,C4='#1F4E79','#C0504D','#2E8B57','#7F6000'
P=pd.read_csv(f'{RUN}/panel_dengue.csv',dtype={'cod_dep':str}); P['fecha']=pd.to_datetime(P.fecha).dt.date; D=construir_variables(P).reset_index(drop=True); TR,VA,TE=particionar(D)
meta=joblib.load(f'{RUN}/modelos/meta.joblib'); DEPS=meta['deps']; COLS=meta['cols']
lg=joblib.load(f'{RUN}/modelos/LightGBM.joblib')
ck=torch.load(f'{RUN}/modelos/lstm.pt',weights_only=False)
u,dr,w=ck['cfg']; mod=LSTMDengue(3,len(DEPS),u,dr); mod.load_state_dict(ck['state'])
Xt,Et,Yt,it=ventanas(D,TE,DEPS,w); pl=predecir_lstm(mod,ck['norm'],Xt,Et)
order={ix:k for k,ix in enumerate(it)}; pos=[order[ix] for ix in TE.index]
pred={}
pred['LightGBM']={h:a_casos(reconstruir(lg[h].predict(TE[COLS]),TE)) for h in HORIZONTES}
pred['LSTM']={h:a_casos(pl[pos,i]) for i,h in enumerate(HORIZONTES)}
R=pickle.load(open(f'{RUN}/R.pkl','rb'))
# verificación: MAE reproducido igual que en el entrenamiento
for m in ('LightGBM','LSTM'):
    print(m,[round(float(np.abs(pred[m][h]-TE[f'casos_h{h}']).mean()),1) for h in HORIZONTES],[round(R['test'][m][h]['MAE'],1) for h in HORIZONTES])
# por departamento h=3
dd=TE.assign(dep=TE.departamento.astype(str),pl=pred['LightGBM'][3],ps=pred['LSTM'][3])
tab=[]
for dep,s in dd.groupby('dep'):
    tab.append(dict(dep=nombre(dep),casos=int(s.casos_h3.sum()),pers=float((s.casos-s.casos_h3).abs().mean()),
        lgbm=float((s.pl-s.casos_h3).abs().mean()),lstm=float((s.ps-s.casos_h3).abs().mean())))
tab=sorted(tab,key=lambda r:-r['casos']); pickle.dump(tab,open(f'{RUN}/por_dep.pkl','wb'))
for r in tab[:6]: print(r)
# por año LSTM y alerta LSTM ya en R. Figuras
cur=pickle.load(open(f'{RUN}/curvas.pkl','rb'))
f,ax=plt.subplots(1,2,figsize=(7.2,2.9))
ev=cur['curvas_xgb'][3]; k=list(ev)
ax[0].plot(ev[k[0]]['rmse'],color=C1,label='Entrenamiento'); ax[0].plot(ev[k[1]]['rmse'],color=C2,label='Validación 2023')
ax[0].set_title('XGBoost (h = 3): RMSE por árbol',fontsize=9); ax[0].set_xlabel('Número de árboles'); ax[0].set_ylabel('RMSE (variación log)'); ax[0].legend(frameon=False,fontsize=8)
h=cur['lstm']; ax[1].plot(h.epoca,h.perdida_entrenamiento,color=C1,label='Entrenamiento'); ax[1].plot(h.epoca,h.perdida_validacion,color=C2,label='Validación 2023')
ax[1].axvline(cur['ep'],color='#555',ls='--',lw=.8); ax[1].text(cur['ep']+.3,ax[1].get_ylim()[1]*.9,f"parada temprana\n(época {cur['ep']})",fontsize=7.5)
ax[1].set_title('LSTM: pérdida de Huber por época',fontsize=9); ax[1].set_xlabel('Época'); ax[1].legend(frameon=False,fontsize=8)
f.tight_layout(); f.savefig(O+'fig10.png',dpi=220,bbox_inches='tight'); plt.close(f)
print('hist',h.head(3).round(4).values.tolist(), h.tail(2).round(4).values.tolist())
# pronóstico h=3
dd['obj']=pd.to_datetime(dd.fecha)+pd.to_timedelta(21,unit='D')
f,ax=plt.subplots(2,2,figsize=(7.2,5),sharex=True)
for a,dep in zip(ax.ravel(),['LIMA','LA LIBERTAD','PIURA','ICA']):
    s=dd[dd.dep==dep].sort_values('obj')
    a.plot(s.obj,s.casos_h3,color='#222',lw=1.4,label='Observado'); a.plot(s.obj,s.casos,color='#999',lw=1,ls=':',label='Persistencia')
    a.plot(s.obj,s.pl,color=C1,lw=1.2,label='LightGBM'); a.plot(s.obj,s.ps,color=C2,lw=1.2,label='LSTM')
    a.set_title(nombre(dep),fontsize=9); a.tick_params(axis='x',labelrotation=30)
ax[0,0].legend(frameon=False,fontsize=7.5); f.supylabel('Casos semanales',fontsize=9); f.tight_layout(); f.savefig(O+'fig11.png',dpi=220,bbox_inches='tight'); plt.close(f)
# importancia
imp=R['importancia'][:10]; tot=sum(v for _,v in R['importancia'])
f,a=plt.subplots(figsize=(6,3)); nombres=[k for k,_ in imp][::-1]; vals=[100*v/tot for _,v in imp][::-1]
a.barh(nombres,vals,color=C1); a.set_xlabel('% de la ganancia total (XGBoost, h = 3)'); a.grid(axis='y',alpha=0)
f.tight_layout(); f.savefig(O+'fig12.png',dpi=220,bbox_inches='tight'); plt.close(f)
print([(k,round(100*v/tot,1)) for k,v in R['importancia'][:8]])
print(R['peores'][:5])
