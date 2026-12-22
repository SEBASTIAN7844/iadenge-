from PIL import Image
import numpy as np, pandas as pd
im=np.array(Image.open('/mnt/user-data/uploads/7474d3a1-image.jpg').convert('RGB')).astype(int)
R,G,B=im[...,0],im[...,1],im[...,2]
col=((R>200)&(G<150)&(B<140))|((B>170)&(R<130)&(G>120))
tops=[377,1309,2242,3174,4107,5039,5971,6903];bots=[1205,2137,3069,4002,4934,5866,6799,7731]
xs=[(262,1829),(1958,3527),(3656,5225)]
names=['AMAZONAS','ANCASH','APURIMAC','AREQUIPA','AYACUCHO','CAJAMARCA','CALLAO','CUSCO','HUANCAVELICA','HUANUCO','ICA','JUNIN','LA LIBERTAD','LAMBAYEQUE','LIMA','LORETO','MADRE DE DIOS','PASCO','PIURA','PUNO','SAN MARTIN','TUMBES','UCAYALI']
x=pd.read_excel('/mnt/user-data/uploads/1ddcb0d5-casos_totales_por_a_o_y_departamentos_2021_2026_dengue_per_.xlsx').set_index('geo')
P=pd.read_csv('/home/claude/out/app/panel_dengue.csv');P['fecha']=pd.to_datetime(P.fecha)
out=[];rep=[]
for k,n in enumerate(names):
    r,c=divmod(k,3)
    y0,y1,x0,x1=tops[r]+3,bots[r]-3,xs[c][0]+3,xs[c][1]-3
    m=col[y0:y1,x0:x1]
    X0=0; w=1493/98.0
    if m.sum()==0: hp=np.zeros(98)
    else:
        base=np.where(m.any(1))[0].max()
        hp=[]
        for i in range(98):
            a=int(round(X0+i*w+3));b=int(round(X0+(i+1)*w-3))
            sub=m[:,a:b]
            if not sub.any(): hp.append(0);continue
            t=np.where(sub.any(1))[0].min()
            hp.append(base-t+1)
        hp=np.array(hp,float)
    tot26=x.loc[n,'(SE 45)_2026']
    s=hp[53:].sum()
    s25=hp[:53].sum(); p25=P[(P.departamento==n)&(P.anio==2025)].casos.sum()
    sc=(tot26+p25)/(s+s25) if (p25>=1000 and s25>=0.3*s and s+s25>0) else (tot26/s if s>0 else 0)
    v=hp*sc
    rep.append((n,tot26,round(v[53:].sum()),round(v[:53].sum()),p25,''))
    for i in range(45):
        out.append((n,i+1,hp[53+i],v[53+i]))
d=pd.DataFrame(out,columns=['departamento','sem26','px','est'])
d.to_csv('digit26.csv',index=False)
print(pd.DataFrame(rep,columns=['dep','tot26_oficial','2026_img','2025_img','2025_panel','calib']).to_string())
