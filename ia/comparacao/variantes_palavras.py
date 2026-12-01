"""Variantes da regra de palavras: mínimo de vezes e prioridade contra o modelo (ajuste só na validação)."""
import sys
exec(open(__file__.replace("variantes_palavras", "com_historico"), encoding="utf-8").read().split('cfg = av.carregar_config()')[0])
cfg = av.carregar_config()
val, teste = dividir_validacao_teste(gerar_usuarios(42), 42)
dv, dt = av._dados(val, cfg), av._dados(teste, cfg)

def regra(d, n, resto, tau, minimo, fraca):
    exata, cont = {}, defaultdict(Counter)
    for i in range(n):
        exata[d.chaves[i]] = d.y[i]
        for w in palavras(d.descs[i]):
            cont[w][d.y[i]] += 1
    saida = []
    for i in resto:
        if d.chaves[i] in exata:
            saida.append(exata[d.chaves[i]]); continue
        cands = []
        for w in sorted(palavras(d.descs[i])):
            c = cont.get(w)
            if c:
                cat, q = max(sorted(c.items()), key=lambda x: x[1])
                s = q / (sum(c.values()) + 0.5)
                if s >= tau:
                    cands.append((q >= minimo, s, q, cat))
        melhor = max(cands, key=lambda x: (x[0], x[1], x[2])) if cands else None
        mod = mapear(classe_do_extrato(d.descs[i]), d.cats)
        if melhor and melhor[0]: saida.append(melhor[3])
        elif mod >= 0: saida.append(mod)
        elif melhor and fraca: saida.append(melhor[3])
        else: saida.append(-1)
    return np.array(saida)

def curva(dados, args, ns):
    out = []
    for n in ns:
        pr, yy = [], []
        for d in dados:
            resto = np.arange(n, len(d.y)); pr.append(regra(d, n, resto, *args)); yy.append(d.y[resto])
        out.append(medir(pr, yy))
    return out

res = []
for tau in (0.6, 0.75, 0.8):
    for minimo in (1, 2, 3):
        for fraca in (True, False):
            r = curva(dv, (tau, minimo, fraca), (5, 20, 50, 100))
            ac = np.mean([a for a, _, _ in r]); er = np.mean([e for _, e, _ in r])
            res.append((ac - er, ac - 2 * er, (tau, minimo, fraca), ac, er))
            print(f"tau={tau} min={minimo} fraca={fraca}: acerto {ac:.3f} erro {er:.3f} | a-e {ac-er:.3f} | a-2e {ac-2*er:.3f}")
for rotulo, i in (("a-e", 0), ("a-2e", 1)):
    m = max(res, key=lambda x: x[i])[2]
    print("\nmelhor", rotulo, m, "no teste:")
    for n, (a, e, s) in zip(av.NS, curva(dt, m, av.NS)):
        print(f"  n={n:3}: acerto {a:.3f} / erro {e:.3f} / sem {s:.3f}")
