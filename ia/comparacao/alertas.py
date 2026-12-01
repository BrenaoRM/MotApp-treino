import sys, unicodedata, re
from collections import Counter
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1])); sys.dont_write_bytecode = True
import numpy as np, pandas as pd
from exportar_modelo import gastos_finia
df = gastos_finia(); df["is_anomaly"] = df.is_anomaly.astype(bool)
def chave(s): return re.sub(r"\s+"," ","".join(c for c in unicodedata.normalize("NFD",s.lower()) if not unicodedata.combining(c))).strip()
print("anomalias:", dict(df[df.is_anomaly].anomaly_type.value_counts()), "de", len(df))
def rodar(col, k, visitas, habitual):
    marc = []
    for _, g in df.groupby("user_id"):
        g = g[g.date > g.date.max() - pd.DateOffset(months=6)].sort_values("date", kind="stable")
        pares = Counter((chave(r[col]), round(-r.amount*100)) for _, r in g.iterrows())
        ant = {}
        for i, r in g.iterrows():
            c, v = chave(r[col]), round(-r.amount*100)
            hist = ant.setdefault(c, [])
            m = None
            if v >= 3000:
                if pares[(c, v)] <= habitual and any(hv == v and (r.date - hd).days <= 3 for hd, hv in hist): m = "DUPLICADO"
                elif len(hist) >= visitas and v >= k*np.median([hv for _, hv in hist]): m = "ALTO"
            hist.append((r.date, v))
            if m: marc.append((i, m))
    ids = [i for i, _ in marc]
    certos = df.loc[ids].is_anomaly.sum()
    por = {m: (int(df.loc[[i for i, x in marc if x == m]].is_anomaly.sum()), int((~df.loc[[i for i, x in marc if x == m]].is_anomaly).sum())) for m in ("DUPLICADO","ALTO")}
    tot = df.is_anomaly.sum()
    rec = df.loc[ids].query("is_anomaly").anomaly_type.value_counts() / df[df.is_anomaly].anomaly_type.value_counts()
    print(f"{col:11} k={k} visitas={visitas} habitual<={habitual}: marcados {len(ids)} P={certos/max(1,len(ids)):.2f} R={certos/tot:.2f} (certos,falsos) {por} revocação por tipo {rec.round(2).to_dict()}")
for col in ("description", "merchant"):
    for k in (2, 2.5, 3):
        rodar(col, k, 3, 3)
    rodar(col, 2.5, 3, 999)
