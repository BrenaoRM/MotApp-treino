"""
Depois da geração, sem ninguém olhando: espera `geracao.fim`, mede a memória com 20 passos (16 bits e, se não servir,
4 bits), treina o contrato 5 (retomando se cair), exporta o adaptador e avalia. Escreve em treino_auto.log; no fim,
treino_auto.fim. Rodar de novo retoma de onde parou.

    Start-Process <venv>\\python.exe treinar_auto.py -WindowStyle Hidden
"""
import datetime
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import treinar_lora as tl

AQUI = Path(__file__).resolve().parent
GERADOS = AQUI / "dados" / "gerados"
LOG, ESTADO, FIM = GERADOS / "treino_auto.log", GERADOS / "treino_auto.json", GERADOS / "treino_auto.fim"
BASE = "Qwen3.5-2B"
LORA = AQUI / "modelos" / "lora"
GGUF = AQUI / "modelos" / "gguf"
BASE_GGUF = GGUF / "qwen35-2b-base-q4km.gguf"
ADAPTADOR = GGUF / "motapp-c5-adaptador.gguf"
MINIMO_DE_CONVERSAS = 4000
LIMITE_DE_PICO_GB = 5.7  # a placa tem 6 GB e o Windows usa um pouco: acima disso ele empurra para a RAM e fica lento
MAX_HORAS_EM_16_BITS = 14
PASSOS_DE_MEDIDA = 20
OCULTO = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def anotar(texto):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("%s  %s\n" % (datetime.datetime.now().strftime("%d/%m %H:%M:%S"), texto))


def passos_totais(n_treino, lote_efetivo=16):
    return math.ceil(n_treino / lote_efetivo) * tl.EPOCAS


def esperar_geracao(fim, dormir=time.sleep):
    """Quantas conversas a geração deixou, ou None se foram poucas para treinar."""
    while not Path(fim).exists():
        dormir(60)
    n = int(Path(fim).read_text(encoding="utf-8").split()[-1])
    return n if n >= MINIMO_DE_CONVERSAS else None


def ler_medida(log, codigo):
    achou = re.findall(r"\[medida\] ([0-9.]+) s por passo, pico ([0-9.]+) GB", log)
    if codigo != 0 or not achou:
        return {"ok": False, "segundos_por_passo": None, "pico_gb": None}
    segundos, pico = achou[-1]
    return {"ok": True, "segundos_por_passo": round(float(segundos), 1), "pico_gb": float(pico)}


def _serve(m, passos):
    return m["ok"] and m["pico_gb"] <= LIMITE_DE_PICO_GB and m["segundos_por_passo"] * passos / 3600 <= MAX_HORAS_EM_16_BITS


def escolher(medidas, passos):
    """16 bits quando cabe e termina a tempo (o guia desaconselha 4 bits no Qwen3.5); senão 4; None se nada rodou."""
    if _serve(medidas[16], passos):
        return 16
    if medidas.get(4, {}).get("ok"):
        return 4
    return 16 if medidas[16]["ok"] else None


def escolher_medindo(medir, passos):
    medidas = {16: medir(16)}
    if not _serve(medidas[16], passos):
        medidas[4] = medir(4)
    return escolher(medidas, passos), medidas


def insistir(rodar, tentativas=5, dormir=time.sleep):
    for _ in range(tentativas):
        if rodar() == 0:
            return True
        dormir(120)
    return False


def _rodar(args, saida):
    anotar("rodando: " + " ".join(str(a) for a in args))
    with open(saida, "ab") as f:
        codigo = subprocess.call([sys.executable, "-u", *map(str, args)], cwd=AQUI, stdout=f, stderr=subprocess.STDOUT,
                                 creationflags=OCULTO)
    anotar("saiu com %d" % codigo)
    return codigo


def _medir(bits):
    pasta = LORA / ("c5-medida%d-%s" % (bits, datetime.datetime.now().strftime("%d%H%M%S")))
    pasta.mkdir(parents=True)
    codigo = _rodar(["treinar_lora.py", "--base", BASE, "--contrato", 5, "--bits", bits, "--saida", pasta,
                     "--passos", PASSOS_DE_MEDIDA, "--max-valid", 4], pasta / "stdout.log")
    log = pasta / "treino.log"
    medida = ler_medida(log.read_text(encoding="utf-8") if log.exists() else "", codigo)
    anotar("medida em %d bits: %s" % (bits, medida))
    return medida


def main():
    FIM.unlink(missing_ok=True)
    (GERADOS / "treino_auto.pid").write_text(str(__import__("os").getpid()))
    resultado = "INTERROMPIDO"
    try:
        anotar("esperando a geração")
        n = esperar_geracao(GERADOS / "geracao.fim")
        if n is None:
            resultado = "sem conversas suficientes"
            return
        treino, _ = tl.carregar_dados(dir_dados=GERADOS, contrato=5)
        passos = passos_totais(len(treino))
        anotar("geração com %d conversas; %d de treino, %d passos" % (n, len(treino), passos))
        estado = json.loads(ESTADO.read_text(encoding="utf-8")) if ESTADO.exists() else {}
        if "bits" not in estado:
            time.sleep(60)  # o professor acabou de sair da placa
            bits, medidas = escolher_medindo(_medir, passos)
            if bits is None:
                resultado = "o treino não rodou em nenhuma precisão"
                return
            estado = {"bits": bits, "medidas": medidas, "passos": passos}
            ESTADO.write_text(json.dumps(estado, indent=1), encoding="utf-8")
            anotar("escolhido %d bits; previsão %.1f h" % (bits, medidas[bits]["segundos_por_passo"] * passos / 3600))
        saida = LORA / "c5"
        saida.mkdir(parents=True, exist_ok=True)
        if not insistir(lambda: _rodar(["treinar_lora.py", "--base", BASE, "--contrato", 5, "--bits", estado["bits"],
                                        "--saida", saida], saida / "stdout.log")
                        or (0 if (saida / "final" / "adapter_config.json").exists() else 1)):
            resultado = "o treino falhou"
            return
        if _rodar(["exportar_gguf.py", "--lora", saida / "final", "--adaptador", ADAPTADOR, "--base-gguf", BASE_GGUF,
                   "--base", tl.dir_base(BASE)], GERADOS / "exportacao5.log"):
            resultado = "treinado, mas a exportação falhou"
            return
        if _rodar(["avaliar_conversa.py", "--modelo", BASE_GGUF, "--adaptador", ADAPTADOR], GERADOS / "avaliacao5.log"):
            resultado = "treinado e exportado, mas a avaliação falhou"
            return
        resultado = "completo"
    except Exception as erro:  # noqa: BLE001 - ninguém está olhando: a causa precisa ficar escrita
        anotar("erro: %r" % erro)
        raise
    finally:
        anotar("fim: " + resultado)
        FIM.write_text(resultado + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
