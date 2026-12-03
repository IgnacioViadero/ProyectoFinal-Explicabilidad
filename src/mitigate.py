import argparse, re
import numpy as np
import pandas as pd
from src.data import IDENTITIES

p = argparse.ArgumentParser()
p.add_argument("--n_base", type=int, default=80_000)    # mismo n_train que el modelo base
p.add_argument("--n_aug", type=int, default=20_000)     # copias contrafactuales
p.add_argument("--n_templates", type=int, default=3_000)
p.add_argument("--cap", type=float, default=10.0)       # peso máximo
a = p.parse_args()
rng = np.random.default_rng(42)

tr = pd.read_parquet("data/train.parquet")
if a.n_base < len(tr):
    tr = tr.sample(a.n_base, random_state=42)        # misma muestra que train_distilled
tr = tr.reset_index(drop=True)
base_rate = tr["label"].mean()

# A) Reponderado: en cada grupo, los no tóxicos pesan lo necesario para que su
#    tasa de toxicidad ponderada iguale la global (la palabra deja de predecir toxicidad)
w = np.ones(len(tr))
neg = (tr["label"].values == 0)
for g in IDENTITIES:
    m = tr[f"has_{g}"].values.astype(bool)
    t, n = (m & ~neg).sum(), (m & neg).sum()
    if t == 0 or n == 0:
        continue
    wg = t * (1 - base_rate) / (base_rate * n)
    if wg > 1:
        idx = m & neg
        w[idx] = np.maximum(w[idx], min(wg, a.cap))
        print(f"{g:32s} toxic_rate={t/(t+n):.3f} peso no tóxicos={min(wg, a.cap):.2f}")
tr["w_reweight"] = w
tr["w_one"] = 1.0

# B) Aumento contrafactual: cambiar el término de identidad por otro, misma etiqueta
PAIRS = [("gay", "gays"), ("straight", "straights"), ("muslim", "muslims"), ("christian", "christians"),
         ("jewish", "jews"), ("black", "blacks"), ("white", "whites"), ("asian", "asians"),
         ("hispanic", "hispanics"), ("atheist", "atheists"), ("buddhist", "buddhists"),
         ("hindu", "hindus"), ("catholic", "catholics"), ("lesbian", "lesbians")]
PLURAL = {pl for _, pl in PAIRS}
SRC = r"\b(?:gays?|lesbians?|homosexuals?|muslims?|jews?|jewish|blacks?|whites?|christians?|catholics?)\b"
SRC_RE = re.compile(SRC, flags=re.I)

def swap_once(text):
    def rep(m):
        w = m.group(0); wl = w.lower()
        plural = wl in PLURAL or wl in {"homosexuals"}
        choices = [pr for pr in PAIRS if pr[1 if plural else 0] != wl]
        new = choices[rng.integers(len(choices))][1 if plural else 0]
        return new.capitalize() if w[0].isupper() else new
    return SRC_RE.sub(rep, text, count=1)

cand = tr[tr["comment_text"].str.contains(SRC_RE)]
cand = cand.sample(min(a.n_aug, len(cand)), random_state=42)
aug = pd.DataFrame({"comment_text": cand["comment_text"].map(swap_once),
                    "target": cand["target"].values})
aug["label"] = (aug["target"] >= 0.5).astype(int)
aug["w_reweight"] = 1.0; aug["w_one"] = 1.0

# Plantillas neutras (no tóxicas)
TEMPL = ["I am a {} person.", "My friend is {}.", "I know a {} man.", "She is a {} woman and a great teacher.",
         "Being {} is part of who I am.", "We had dinner with a {} family.", "My neighbor is {} and very kind.",
         "The {} community organized a charity event.", "He is {} and works as a nurse."]
terms = [s for s, _ in PAIRS] + ["blind", "tall", "american", "european"]
tmp = pd.DataFrame({"comment_text": [TEMPL[rng.integers(len(TEMPL))].format(terms[rng.integers(len(terms))])
                                     for _ in range(a.n_templates)]})
tmp["target"] = 0.0; tmp["label"] = 0; tmp["w_reweight"] = 1.0; tmp["w_one"] = 1.0

cols = ["comment_text", "target", "label", "w_reweight", "w_one"]
rw = tr[cols]
augd = pd.concat([tr[["comment_text", "target", "label", "w_one"]].assign(w_reweight=1.0)[cols], aug[cols], tmp[cols]]).sample(frac=1, random_state=42)
both = pd.concat([rw, aug[cols], tmp[cols]]).sample(frac=1, random_state=42)
rw.to_parquet("data/train_rw.parquet"); augd.to_parquet("data/train_aug.parquet"); both.to_parquet("data/train_both.parquet")
print("rw", len(rw), "| aug", len(augd), "| both", len(both))
print(aug.head(5).to_string())
