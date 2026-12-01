"""Gerador de conversas do contrato 5, com um professor falso."""
import json
import random
import re
import threading

import pytest

import contrato5
import gerar_conversas as gc


def fato(frase, itens=(), periodo=None):
    return {"ferramenta": "CONSULTAR", "periodo": periodo, "frase": frase,
            "itens": [{"rotulo": r, "tipo": t, "valor": v} for r, t, v in itens]}


def chamada(f, args, resultado):
    return {"f": f, "args": args, "ordem": list(args), "resultado": resultado}


CENARIO = {
    "id": 0, "perfil": "estudante", "hoje": "2026-11-20", "mes_atual": "2026-11", "nome": "Ana",
    "nomes": {"gastos": ["Lazer", "Comida"], "ganhos": ["Salário"], "cartoes": ["Nubank", "Inter"]},
    "resumo": fato("RESUMO (valores em reais)\nHoje: 20/11/2026. Mês aberto: novembro.\nNovembro até hoje: gastos R$ 900.",
                   [(None, "reais", "900"), (None, "numero", "20"), (None, "numero", "11"), (None, "numero", "2026")]),
    "chamadas": [
        chamada("consultar", {"periodo": "anterior", "categoria": "Lazer"},
                fato("Em outubro você gastou R$ 320 em Lazer.", [("Lazer", "reais", "320")], "outubro")),
        chamada("consultar", {"periodo": "2026-09", "categoria": "Lazer"},
                fato("Em setembro você gastou R$ 150 em Lazer.", [("Lazer", "reais", "150")], "setembro")),
        chamada("fatura", {"cartao": "Nubank"},
                fato("Fatura de novembro: Nubank R$ 250, em aberto.", [("Nubank", "reais", "250")], "novembro")),
        chamada("metas", {}, fato("Você não tem metas cadastradas.")),
        chamada("registrar_gasto", {"valor": "18", "descricao": "lanche", "categoria": "Comida"},
                fato("Cartão de confirmação na tela, com R$ 18. Nada foi gravado ainda.", [(None, "reais", "18")])),
        chamada("simular", {"categoria": "Lazer", "percentual": "10"},
                fato("Cortando 10% de Lazer em novembro: economia de R$ 32.",
                     [(None, "porcento", "10"), ("Lazer", "reais", "32")])),
    ],
}


def mensagem(pedido):
    """Uma pessoa obediente: diz o que a chamada pede (menos o que deve faltar)."""
    if pedido.tipo == "falta_resposta":
        campo = {"consultar": "periodo", "fatura": "cartao", "simular": "percentual"}[pedido.chamada["f"]]
        return palavras(campo, pedido.chamada["args"][campo])
    if pedido.chamada is None:
        return {"leve": "oi, tudo bem?", "geral": "o que é reserva de emergência?"}.get(pedido.tipo, "e aí, como tá?")
    ditos = [palavras(k, v) for k, v in pedido.chamada["args"].items() if k != pedido.falta]
    assunto = {"consultar": "quanto foi", "fatura": "a fatura", "metas": "as metas", "simular": "se eu cortar",
               "como_economizar": "onde economizar"}.get(pedido.chamada["f"], "")
    return " ".join(d for d in ["me diz", assunto] + ditos if d)


def palavras(campo, valor):
    meses = {"anterior": "mes passado", "atual": "esse mes", "2026-09": "setembro"}
    if campo in ("periodo", "mes"):
        return meses.get(valor, valor)
    return {"percentual": "%s%%" % valor, "valor": "%s reais" % valor}.get(campo, valor)


def resposta(pedido):
    if pedido.tipo == "falta":
        return {"periodo": "De qual período você quer ver?", "cartao": "De qual cartão?",
                "percentual": "Quanto quer cortar?"}[pedido.falta]
    if pedido.tipo == "resumo":
        return "Em novembro você gastou R$ 900."
    if pedido.tipo in ("consulta", "acompanhamento", "falta_resposta") and pedido.chamada:
        return pedido.chamada["resultado"]["frase"]
    contador[pedido.tipo] = contador.get(pedido.tipo, 0) + 1
    variantes = {"leve": ["Tudo ótimo por aqui!", "Que bom, é só chamar.", "Estou aqui para ajudar."],
                 "geral": ["Guardar um pouco todo mês ajuda bastante.", "Anotar cada compra já muda o jogo."],
                 "gasto": ["Confira o cartão antes de salvar.", "É só conferir e tocar em salvar."],
                 "sem_dado": ["Essa informação o app não tem.", "Isso eu não consigo ver por aqui."],
                 "acompanhamento": ["Foi o que mais pesou."]}[pedido.tipo]
    return variantes[contador[pedido.tipo] % len(variantes)]


contador = {}


class Professor:
    """Responde conforme o papel pedido; `pessoa`, `assistente` e `nota` podem ser trocados por teste."""

    def __init__(self, pessoa=mensagem, assistente=resposta, nota="SIM"):
        self.pessoa, self.assistente, self.nota = pessoa, assistente, nota

    def __call__(self, pedido, seed):
        if pedido.papel == "juiz":
            return self.nota
        return self.pessoa(pedido) if pedido.papel == "pessoa" else self.assistente(pedido)


def gerar(tipos, professor=None, semente=1):
    return gc.montar_conversa(CENARIO, tipos, professor or Professor(), random.Random(semente))


def texto(conversa):
    return "".join(p[0] for p in conversa["partes"])


def treinados(conversa):
    return "".join(p[0] for p in conversa["partes"] if p[1])


@pytest.mark.parametrize("tipo", gc.TIPOS)
def test_cada_tipo_vira_uma_conversa_no_formato_do_contrato(tipo):
    tipos = ["consulta", tipo] if tipo == "acompanhamento" else [tipo]
    c = gerar(tipos)
    assert c is not None, tipo
    t = texto(c)
    assert t.startswith(contrato5.prefixo(CENARIO["resumo"]["frase"]))
    assert c["partes"][0][1] is False
    assert t.endswith(contrato5.FIM)
    # só se treina o que o assistente escreve
    for parte, treina in c["partes"]:
        assert not treina or (parte.endswith(contrato5.FIM) and "<|im_start|>" not in parte), parte
        assert treina or "<|im_start|>user" in parte or "<|im_start|>system" in parte or parte == contrato5.ABRE_RESPOSTA
    for chamada_lida in contrato5.ler_chamadas(treinados(c)):
        problema = contrato5.problema(chamada_lida, ["Lazer", "Comida"], ["Salário"], ["Nubank", "Inter"])
        assert problema is None or problema.startswith("FALTA")


def test_consulta_mostra_a_chamada_o_resultado_e_a_resposta():
    c = gerar(["consulta"])
    t = texto(c)
    assert "<tool_call>\n<function=" in treinados(c)
    assert "<tool_response>\n" in t and "<tool_response>" not in treinados(c)
    assert c["trocas"][0]["tipo"] == "consulta"


def test_falta_informacao_pergunta_antes_e_so_depois_consulta():
    for semente in range(12):
        c = gerar(["falta"], semente=semente)
        trocas = c["trocas"]
        assert len(trocas) == 2 and trocas[0]["tipo"] == "falta"
        assert trocas[0]["resposta"].endswith("?") and not any(ch.isdigit() for ch in trocas[0]["resposta"])
        assert trocas[1]["chamada"]["f"] in ("consultar", "fatura", "simular")
        if trocas[0]["chamada"] is not None:
            assert "FALTA: " in texto(c)


def test_resposta_com_numero_inventado_e_recusada():
    professor = Professor(assistente=lambda p: "Em outubro foram R$ 999 em Lazer.")
    assert gerar(["consulta"], professor) is None


def test_resposta_com_fala_de_bastidor_ou_markdown_e_recusada():
    for ruim in ("Segundo o resumo, está tudo certo.", "**Tudo certo** por aqui.", "Usei a função metas.",
                 "Eu gastei pouco este mês."):
        assert gerar(["leve"], Professor(assistente=lambda p: ruim)) is None, ruim


def test_fala_que_o_juiz_reprova_e_recusada():
    assert gerar(["consulta"], Professor(nota="NAO")) is None
    assert gerar(["consulta"], Professor(nota="NÃO.")) is None
    assert gerar(["consulta"], Professor(nota="SIM")) is not None


def test_juiz_so_confere_as_falas_que_trazem_dados():
    for tipo in ("leve", "gasto"):
        assert gerar([tipo], Professor(nota="NAO")) is not None, tipo


def test_mensagem_que_nao_diz_o_periodo_nao_serve_de_consulta():
    professor = Professor(pessoa=lambda p: "quanto gastei com lazer?")
    assert gerar(["consulta"], professor) is None


@pytest.mark.parametrize("mensagem,args,serve", [
    ("quanto gastei com lazer mes passado", {"periodo": "anterior", "categoria": "Lazer"}, True),
    ("quanto foi de lazer em outubro?", {"periodo": "anterior", "categoria": "Lazer"}, True),
    ("quanto foi de lazer em setembro", {"periodo": "2026-09", "categoria": "Lazer"}, True),
    ("quanto foi de lazer", {"periodo": "2026-09", "categoria": "Lazer"}, False),
    ("gastos de outubro", {"periodo": "anterior", "categoria": "Lazer"}, False),
    ("gastos dos ultimos 3 meses", {"periodo": "ultimos_3"}, True),
    ("quanto saiu esse mês", {"periodo": "atual"}, True),
    ("quanto saiu", {"periodo": "atual"}, False),
    ("como tá a fatura do nubank", {"cartao": "Nubank"}, True),
    ("como tá a fatura", {"cartao": "Nubank"}, False),
])
def test_mensagem_precisa_dizer_o_que_a_chamada_usa(mensagem, args, serve):
    assert gc.mensagem_serve(mensagem, {"f": "consultar", "args": args}, "2026-11") is serve


def test_mensagem_com_dado_que_falta_nao_pode_dizer_o_dado():
    assert gc.diz_o_dado("quanto gastei com lazer em outubro", "periodo", "anterior", "2026-11")
    assert not gc.diz_o_dado("quanto gastei com lazer", "periodo", "anterior", "2026-11")
    assert gc.diz_o_dado("fatura do inter", "cartao", "Inter", "2026-11")
    assert not gc.diz_o_dado("e a fatura?", "cartao", "Inter", "2026-11")


def test_repeticao_recusa_o_mesmo_comeco_demais_e_respostas_iguais():
    filtro = gc.Repeticao(limite=2)
    assert filtro.aceita(["Em outubro foram R$ 1."])
    filtro.usar(["Em outubro foram R$ 1."])
    assert not filtro.aceita(["Em outubro foram R$ 1."])  # igual
    assert filtro.aceita(["Em outubro foram R$ 2."])
    filtro.usar(["Em outubro foram R$ 2."])
    assert not filtro.aceita(["Em outubro foram R$ 3."])  # mesmo começo
    assert filtro.aceita(["No mês passado saíram R$ 3."])
    # perguntas curtas de confirmação podem repetir
    filtro.usar(["Qual mês?"])
    assert filtro.aceita(["Qual mês?"])


def test_geracao_retomavel_e_amostra_legivel(tmp_path):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")
    contador = {"n": 0}

    def assistente(pedido):
        contador["n"] += 1
        return resposta(pedido) if pedido.tipo == "falta" else "%s Variante %s." % (resposta(pedido), "abcdefghij"[contador["n"] % 10])

    saida = tmp_path / "conversas.jsonl"
    professor = Professor(assistente=assistente)
    gc.gerar(cenarios, saida, 4, professor, workers=1, log=lambda s: None)
    primeiras = saida.read_text(encoding="utf-8").splitlines()
    assert len(primeiras) == 4
    gc.gerar(cenarios, saida, 6, professor, workers=1, log=lambda s: None)
    linhas = saida.read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 6 and linhas[:4] == primeiras
    assert len({json.loads(l)["id"] for l in linhas}) == 6
    amostra = gc.amostra(saida)
    assert amostra.count("## Conversa ") == 6 and "**Pessoa:**" in amostra and "**IA:**" in amostra


# ---------------------------------------------------------------- falhas vistas na primeira geração real

@pytest.mark.parametrize("mensagem,f,args,serve", [
    ("quanto gastei este mês?", "consultar", {"periodo": "atual", "medida": "maior"}, False),
    ("qual meu maior gasto esse mês", "consultar", {"periodo": "atual", "medida": "maior"}, True),
    ("quantas vezes pedi lazer esse mes", "consultar", {"periodo": "atual", "categoria": "Lazer", "medida": "quantidade"}, True),
    ("onde gastei mais esse mes", "consultar", {"periodo": "atual", "agrupar": "categoria"}, True),
    ("quanto saiu esse mes", "consultar", {"periodo": "atual", "agrupar": "categoria"}, False),
    ("e minhas metas, como tão?", "como_economizar", {}, False),
    ("onde dá pra economizar?", "como_economizar", {}, True),
    ("como tão minhas metas", "metas", {}, True),
    ("quais contas são fixas todo mês", "recorrentes", {}, True),
    ("quanto ta o dolar", "recorrentes", {}, False),
])
def test_mensagem_precisa_ser_sobre_o_que_a_chamada_consulta(mensagem, f, args, serve):
    assert gc.mensagem_serve(mensagem, {"f": f, "args": args}, "2026-11") is serve


@pytest.mark.parametrize("resposta", [
    "Em outubro você gastou R$ 320 em Lazer, dentro do seu limite mensal.",
    "Em outubro foram R$ 320 em Lazer, acima da média.",
    "Em outubro foram R$ 320 em Lazer, está dentro do padrão.",
])
def test_comparacao_que_os_dados_nao_mostram_e_recusada(resposta):
    assert gerar(["consulta"], Professor(assistente=lambda p: resposta)) is None


def test_comparacao_que_o_resultado_traz_passa():
    base = [fato("Em outubro você gastou R$ 320 em Lazer, acima da média de R$ 200.",
                 [("Lazer", "reais", "320"), ("Lazer", "reais", "200")], "outubro")]
    assert gc.avaliar("Em outubro foram R$ 320 em Lazer, acima da média de R$ 200.", base, "2026-11", 2026) is None


def test_so_uma_explicacao_por_consulta():
    professor = Professor()
    for semente in range(40):
        c = gerar(["consulta", "acompanhamento", "acompanhamento", "acompanhamento"], professor, semente)
        if c:
            sem_chamada = [t for t in c["trocas"][1:] if t["chamada"] is None]
            assert len(sem_chamada) <= 1, c["trocas"]


def test_juiz_ve_a_pergunta_os_dados_e_a_resposta():
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "juiz":
            vistos.append(pedido.usuario)
        return Professor()(pedido, seed)

    c = gc.montar_conversa(CENARIO, ["consulta"], professor, random.Random(1))
    troca = c["trocas"][0]
    assert "DADOS:" in vistos[0] and troca["pergunta"] in vistos[0] and troca["resposta"] in vistos[0]
    assert troca["dados"] in vistos[0]


def test_mensagem_copiada_dos_exemplos_e_recusada():
    assert gerar(["leve"], Professor(pessoa=lambda p: gc.EXEMPLOS[0])) is None


# ---------------------------------------------------------------- falhas vistas na segunda geração real

def test_categoria_que_a_consulta_nao_trouxe_e_recusada():
    resultado = fato("De 12 a 19 de novembro você gastou R$ 181.", [(None, "reais", "181")], "12 a 19 de novembro")
    ruim = "De 12 a 19 de novembro você gastou R$ 181 com Lazer."
    assert gc.avaliar(ruim, [resultado], "2026-11", 2026, resultado, nomes=["Lazer"]) == "categoria"
    assert gc.avaliar("De 12 a 19 de novembro foram R$ 181.", [resultado], "2026-11", 2026, resultado, nomes=["Lazer"]) is None


def test_valor_que_nao_veio_da_consulta_e_recusado():
    assert gerar(["consulta"], Professor(assistente=lambda p: "Em novembro você gastou R$ 900.")) is None


@pytest.mark.parametrize("resposta", [
    "Em outubro foram R$ 320 em Lazer, menos do que você costuma gastar.",
    "Em outubro foram R$ 320 em Lazer, perto do seu orçamento.",
    "Em outubro foram R$ 320 em Lazer, o resultado mostra isso.",
])
def test_mais_comparacoes_sem_base_e_bastidor(resposta):
    assert gerar(["consulta"], Professor(assistente=lambda p: resposta)) is None


def test_conselho_geral_pode_falar_em_orcamento():
    c = gerar(["geral"], Professor(assistente=lambda p: "Montar um orçamento simples já ajuda."))
    assert c is not None


def test_resposta_ou_mensagem_repetida_na_mesma_conversa_e_recusada():
    assert gerar(["leve", "leve"], Professor(assistente=lambda p: "Tudo ótimo por aqui!")) is None
    assert gerar(["leve", "geral"], Professor(pessoa=lambda p: "e ai, tudo certo?")) is None


def test_gasto_anotado_e_um_aviso_nao_uma_pergunta():
    assert gerar(["gasto"], Professor(pessoa=lambda p: "cadê os 18 do lanche?")) is None


def test_pergunta_do_que_falta_pergunta_pelo_dado_certo():
    for semente in range(6):
        assert gerar(["falta"], Professor(assistente=lambda p: "Pode explicar melhor?" if p.tipo == "falta" else resposta(p)),
                     semente) is None


def test_amostra_diz_quando_o_app_pediu_o_que_faltava(tmp_path):
    for semente in range(40):
        c = gerar(["falta"], semente=semente)
        if c["trocas"][0]["chamada"] is not None:
            break
    arq = tmp_path / "c.jsonl"
    arq.write_text(json.dumps({"id": 0, **c}, ensure_ascii=False) + chr(10), encoding="utf-8")
    assert "o app pede o que falta" in gc.amostra(arq)


def test_erro_do_professor_numa_conversa_nao_para_a_geracao(tmp_path):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")
    chamadas = {"n": 0}
    base = Professor()

    def professor(pedido, seed):
        chamadas["n"] += 1
        if chamadas["n"] % 7 == 0:
            raise RuntimeError("professor indisponível: 400")
        return base(pedido, seed)

    assert gc.gerar(cenarios, tmp_path / "c.jsonl", 3, professor, workers=1, log=lambda s: None) == 3


def test_professor_fora_do_ar_para_com_erro(tmp_path):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")

    def professor(pedido, seed):
        raise RuntimeError("professor indisponível")

    with pytest.raises(RuntimeError):
        gc.gerar(cenarios, tmp_path / "c.jsonl", 3, professor, workers=1, log=lambda s: None)


def test_juiz_recebe_uma_conversa_que_cabe_no_contexto_do_professor():
    grande = dict(CENARIO, chamadas=[chamada("consultar", {"periodo": "anterior", "categoria": "Lazer"},
                  fato("Em outubro você gastou R$ 320 em Lazer." + " detalhe" * 200, [("Lazer", "reais", "320")], "outubro"))])
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "juiz":
            vistos.append(pedido.usuario)
        if pedido.papel == "assistente":
            return "Em outubro foram R$ 320 em Lazer."
        return Professor()(pedido, seed)

    assert gc.montar_conversa(grande, ["consulta"], professor, random.Random(1))
    assert len(vistos[0]) < 1500


# ---------------------------------------------------------------- correções depois da primeira amostra

RESUMO_COM_SECOES = fato(
    "RESUMO (valores em reais)\nHoje: 20/11/2026. Mês aberto: novembro.\nCategorias: de gasto Lazer, Comida; de ganho Salário\n"
    "Novembro até hoje: gastos R$ 900; ganhos R$ 3.000; sobra R$ 2.100.\nCartões:\n"
    "- Nubank: fatura de novembro R$ 250 em aberto, fecha 25/11, vence 05/12\nMetas: Viagem R$ 1.200 de R$ 5.000",
    [(None, "reais", "900"), (None, "reais", "3.000"), (None, "reais", "2.100"), ("Nubank", "reais", "250"),
     ("Nubank", "numero", "25"), ("Nubank", "numero", "11"), ("Nubank", "numero", "05"), ("Nubank", "numero", "12"),
     ("Viagem", "reais", "1.200"), ("Viagem", "reais", "5.000")])


def test_as_secoes_do_resumo_sao_separadas_sem_o_cabecalho():
    secoes = gc.secoes_do_resumo(RESUMO_COM_SECOES)
    assert [x["frase"].split(":")[0] for x in secoes] == ["Novembro até hoje", "Cartões", "Metas"]
    cartoes = secoes[1]
    assert cartoes["frase"].count("\n") == 1 and {i["valor"] for i in cartoes["itens"]} == {"250", "25", "11", "05", "12"}


def test_pergunta_sobre_o_resumo_olha_uma_secao_so():
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "assistente":
            vistos.append(pedido.usuario)
            return pedido_secao(pedido)
        return Professor()(pedido, seed)

    def pedido_secao(pedido):
        trecho = pedido.usuario.split("DADOS:\n", 1)[1].split("\n")
        return {"Novembro até hoje": "Em novembro você gastou R$ 900.", "Cartões": "A fatura do Nubank está em R$ 250.",
                "Metas": "Na meta Viagem você tem R$ 1.200."}[trecho[0].split(":")[0]]

    cenario = dict(CENARIO, resumo=RESUMO_COM_SECOES)
    for semente in range(6):
        assert gc.montar_conversa(cenario, ["resumo"], professor, random.Random(semente))
    for u in vistos:
        assert "RESUMO (valores" not in u and sum(x in u for x in ("Novembro até hoje:", "Cartões:", "Metas:")) == 1


def test_resposta_de_consulta_nao_recebe_o_resumo_inteiro():
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "assistente":
            vistos.append(pedido.usuario)
        return Professor()(pedido, seed)

    assert gc.montar_conversa(CENARIO, ["consulta"], professor, random.Random(1))
    assert "RESUMO (valores" not in vistos[0] and "DADOS:" in vistos[0]


@pytest.mark.parametrize("mensagem,args,serve", [
    ("quanto ganhei esse mes", {"periodo": "atual"}, False),
    ("quanto ganhei esse mes", {"periodo": "atual", "tipo": "receita"}, True),
    ("quanto recebi de salario esse mes", {"periodo": "atual", "categoria": "Salário"}, True),
    ("quanto gastei esse mes", {"periodo": "atual", "tipo": "receita"}, False),
])
def test_ganho_e_gasto_nao_se_trocam(mensagem, args, serve):
    assert gc.mensagem_serve(mensagem, {"f": "consultar", "args": args}, "2026-11") is serve


@pytest.mark.parametrize("conselho", [
    "Em outubro foram R$ 320 em Lazer. Pense em reduzir esse valor.",
    "Em outubro foram R$ 320 em Lazer. Se quiser, posso ajudar a cortar.",
    "Em outubro foram R$ 320 em Lazer, então não precisa se preocupar.",
    "Em outubro foram R$ 320 em Lazer, menos do que no mês anterior.",
])
def test_resposta_com_dado_nao_leva_conselho_nem_comparacao_inventada(conselho):
    assert gerar(["consulta"], Professor(assistente=lambda p: conselho)) is None


def test_conselho_vale_quando_a_pessoa_pede_conselho():
    assert gerar(["geral"], Professor(assistente=lambda p: "Pense em guardar um pouco todo mês.")) is not None
    economizar = dict(CENARIO, chamadas=[chamada("como_economizar", {}, fato(
        "Para economizar: revise as assinaturas (R$ 90 por mês).", [(None, "reais", "90")]))])
    assert gc.montar_conversa(economizar, ["consulta"], Professor(
        assistente=lambda p: "Pense em revisar as assinaturas, que valem R$ 90 por mês."), random.Random(1))


def test_comecos_repetidos_de_mensagem_sao_limitados(tmp_path):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")
    n = {"v": 0}

    def professor(pedido, seed):
        n["v"] += 1
        if pedido.papel == "pessoa":
            return "qro saber " + mensagem(pedido) + " %d" % n["v"]
        return Professor()(pedido, seed)

    filtro = gc.Repeticao(limite=3, palavras=2)
    for i in range(3):
        assert filtro.aceita(["qro saber %d agora mesmo" % i])
        filtro.usar(["qro saber %d agora mesmo" % i])
    assert not filtro.aceita(["qro saber outra coisa agora"])


def test_amostra_mostra_os_dados_consultados(tmp_path):
    c = gerar(["consulta"])
    arq = tmp_path / "c.jsonl"
    arq.write_text(json.dumps({"id": 0, **c}, ensure_ascii=False) + chr(10), encoding="utf-8")
    assert "> " + c["trocas"][0]["dados"].split(chr(10))[0] in gc.amostra(arq)


def test_geracao_que_nao_aprova_nada_para_em_vez_de_rodar_para_sempre(tmp_path):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="nenhuma conversa"):
        gc.gerar(cenarios, tmp_path / "c.jsonl", 3, Professor(pessoa=lambda p: ""), workers=1, log=lambda s: None)


# ---------------------------------------------------------------- correções depois da segunda amostra

@pytest.mark.parametrize("tipo", ["leve", "geral", "sem_dado"])
def test_conversa_sem_consulta_nao_recebe_os_dados_da_pessoa(tipo):
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "assistente":
            vistos.append(pedido.usuario)
        return Professor()(pedido, seed)

    sem_vazias = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] != "metas"])
    assert gc.montar_conversa(sem_vazias, [tipo], professor, random.Random(1))
    assert "RESUMO (valores" not in vistos[0] and "R$ 900" not in vistos[0]


@pytest.mark.parametrize("tipo,fala", [
    ("leve", "Tudo bem! Veja os gastos com Lazer."),
    ("leve", "Tudo bem! A fatura do Nubank está aberta."),
    ("geral", "Em novembro você gastou R$ 900, então guarde um pouco."),
    ("geral", "Você já cancelou a assinatura, agora é guardar."),
    ("sem_dado", "Em novembro você gastou R$ 900."),
])
def test_conversa_sem_consulta_nao_fala_dos_dados_da_pessoa(tipo, fala):
    sem_vazias = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] != "metas"])
    assert gc.montar_conversa(sem_vazias, [tipo], Professor(assistente=lambda p: fala), random.Random(1)) is None


def test_pergunta_sem_dado_precisa_admitir_que_nao_sabe():
    sem_vazias = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] != "metas"])
    for fala, serve in (("Isso o app não informa.", True), ("Deve estar em torno do normal.", False)):
        c = gc.montar_conversa(sem_vazias, ["sem_dado"], Professor(assistente=lambda p: fala), random.Random(1))
        assert (c is not None) is serve, fala


@pytest.mark.parametrize("fala", [
    "Em outubro foram R$ 320 em Lazer. Deseja ver mais detalhes?",
    "Em outubro foram R$ 320 em Lazer. Quer ver mais detalhes sobre isso?",
    "Em outubro foram R$ 320 em Lazer no dinheiro.",
    "Em outubro foram R$ 320 em Lazer no cartão Inter.",
])
def test_frase_repetida_e_filtro_que_a_consulta_nao_tem_sao_recusados(fala):
    assert gerar(["consulta"], Professor(assistente=lambda p: fala)) is None


def test_simulacao_nao_e_contada_como_se_ja_tivesse_acontecido():
    so = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] == "simular"])
    ruim = "Cortando 10% de Lazer em novembro, você economizou R$ 32."
    bom = "Cortando 10% de Lazer em novembro, você economizaria R$ 32."
    assert gc.montar_conversa(so, ["consulta"], Professor(assistente=lambda p: ruim), random.Random(1)) is None
    assert gc.montar_conversa(so, ["consulta"], Professor(assistente=lambda p: bom), random.Random(1)) is not None


def test_consulta_precisa_ser_um_pedido_sobre_gasto_ou_ganho():
    args = {"periodo": "ultimos_6", "texto": "mercado"}
    assert not gc.mensagem_serve("o mercado ta bom pra investir nos ultimos 6 meses?", {"f": "consultar", "args": args}, "2026-11")
    assert gc.mensagem_serve("quanto saiu no mercado nos ultimos 6 meses", {"f": "consultar", "args": args}, "2026-11")


def test_o_assunto_do_resumo_vai_em_palavras_de_gente():
    pedidos = []

    def professor(pedido, seed):
        if pedido.papel == "pessoa":
            pedidos.append(pedido.usuario)
            return "como ta meu mes"
        if pedido.papel == "assistente":
            return "Em novembro você gastou R$ 900."
        return "SIM"

    cenario = dict(CENARIO, resumo=fato("RESUMO (valores em reais)\nNovembro até hoje: gastos R$ 900.", [(None, "reais", "900")]))
    assert gc.montar_conversa(cenario, ["resumo"], professor, random.Random(1))
    assert "como está o mês" in pedidos[0] and "sem citar valores" not in pedidos[0]


# ---------------------------------------------------------------- correções depois da terceira amostra

@pytest.mark.parametrize("resposta,motivo", [
    ("Você tem um afazeres pendente para pagar a luz.", "portugues"),
    ("Você tem um afazendeiro pendente.", "portugues"),
    ("São 4 compras de R$ 499 cada.", "cada"),
])
def test_erros_de_lingua_e_de_conta_sao_recusados(resposta, motivo):
    dados = [fato("4 compras em andamento, R$ 499 por mês", [(None, "reais", "499"), (None, "numero", "4")])]
    assert gc.avaliar(resposta, dados, "2026-11", 2026) == motivo


def test_cada_vale_quando_o_dado_diz_cada():
    dados = [fato("2 compras de R$ 50 cada.", [(None, "reais", "50"), (None, "numero", "2")])]
    assert gc.avaliar("São 2 compras de R$ 50 cada.", dados, "2026-11", 2026) is None


@pytest.mark.parametrize("tipo,fala", [
    ("consulta", "Em outubro foram R$ 320 em Lazer. Acesse o app para ver."),
    ("geral", "Para criar metas, vá na seção de metas do app."),
    ("geral", "No mês passado os juros foram aplicados sobre o saldo."),
    ("geral", "Em março os juros costumam subir."),
    ("leve", "Você é bem-sucedido! Boa sorte!"),
    ("consulta", "O gasto está lá em cima: em outubro foram R$ 320 em Lazer."),
    ("consulta", "Sim, está alto: em outubro foram R$ 320 em Lazer."),
])
def test_invencoes_vistas_na_terceira_amostra_sao_recusadas(tipo, fala):
    assert gerar([tipo], Professor(assistente=lambda p: fala)) is None


def test_a_assistente_pode_dizer_quem_e():
    assert gerar(["leve"], Professor(assistente=lambda p: "Sou a assistente do MotApp.")) is not None


def test_duvida_geral_vem_com_os_pontos_certos_e_o_juiz_confere_por_eles():
    vistos = {"assistente": [], "juiz": []}

    def professor(pedido, seed):
        if pedido.papel in vistos:
            vistos[pedido.papel].append(pedido)
        return Professor()(pedido, seed)

    for semente in range(5):
        c = gc.montar_conversa(CENARIO, ["geral"], professor, random.Random(semente))
        assert c and c["trocas"][0]["dados"]
    pontos = vistos["assistente"][0].usuario.split("PONTOS:\n", 1)[1].split("\n")[0]
    assert pontos in vistos["juiz"][0].usuario and vistos["juiz"][0].sistema == gc.SISTEMA_JUIZ_GERAL
    assert gerar(["geral"], Professor(nota="NAO")) is None


def test_toda_duvida_geral_tem_ficha():
    assert len(gc.FICHAS) >= 8
    for assunto, pontos in gc.FICHAS.items():
        assert assunto and len(pontos.split("\n")) >= 3


# ---------------------------------------------------------------- correções da quinta amostra

DADO = [fato("Em novembro: R$ 900.", [("2026-11", "reais", "900")])]


@pytest.mark.parametrize("resposta,motivo", [
    ("Até mais! Deseja ajustar algo else?", "ingles"),
    ("Thanks, até mais!", "ingles"),
    ("A pessoa guardou parte do que ganhou nesse período.", "pessoa"),
    ("O usuário pode conferir a fatura.", "pessoa"),
    ("Vou avisar você assim que tiver novidades sobre a agenda.", "promessa"),
    ("Você quer que eu envie a fatura de qual cartão?", "promessa"),
    ("Posso te lembrar de pagar a luz.", "promessa"),
    ("Te aviso quando a fatura fechar.", "promessa"),
])
def test_erros_da_quinta_amostra_sao_recusados(resposta, motivo):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, livre=True) == motivo


@pytest.mark.parametrize("resposta", [
    "Não posso te avisar, mas a agenda mostra as tarefas.",
    "Anote para lembrar de pagar a luz.",
    "Posso informar o que está na agenda.",
])
def test_frases_parecidas_continuam_valendo(resposta):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, livre=True) is None


def test_palavra_em_ingles_vale_quando_vem_dos_dados():
    dados = [fato("Maior item: The Body Shop.", [])]
    assert gc.avaliar("O maior item foi na The Body Shop.", dados, "2026-11", 2026) is None


@pytest.mark.parametrize("tipo,fala", [
    ("consulta", "Em outubro foram R$ 320 em Lazer porque você saiu mais."),
    ("consulta", "Em outubro foram R$ 320 em Lazer, por causa das festas."),
    ("leve", "O Bitcoin está caindo por fatores de mercado, mas os dados não mostram o motivo exato."),
    ("leve", "Isso acontece devido ao mercado."),
])
def test_motivo_inventado_e_recusado(tipo, fala):
    assert gerar([tipo], Professor(assistente=lambda p: fala)) is None


@pytest.mark.parametrize("tipo,fala", [
    ("leve", "Os dados não mostram porque isso aconteceu."),
    ("leve", "Não sei dizer o porquê."),
    ("geral", "Vale guardar um pouco porque imprevistos acontecem."),
])
def test_explicar_conceito_ou_dizer_que_nao_sabe_continua_valendo(tipo, fala):
    assert gerar([tipo], Professor(assistente=lambda p: fala)) is not None


# ---------------------------------------------------------------- antes da geração completa: nada de conversa inteira no lixo

class FalhaNoComeco(Professor):
    """As primeiras [n] falas da assistente saem vazias (uma troca inteira falha quando n = TENTATIVAS)."""

    def __init__(self, n):
        super().__init__()
        self.faltam = n

    def __call__(self, pedido, seed):
        if pedido.papel == "assistente" and self.faltam:
            self.faltam -= 1
            return ""
        return super().__call__(pedido, seed)


def test_so_a_troca_que_falhou_e_repetida():
    c = gerar(["consulta", "consulta"], FalhaNoComeco(gc.TENTATIVAS))
    assert c and len(c["trocas"]) == 2
    # nada da tentativa que falhou fica na conversa: um turno da pessoa e uma consulta por troca
    assert texto(c).count("<|im_start|>user") == len([p for p in texto(c).split("<|im_start|>user")[1:]]) == 2 + texto(c).count("<tool_response>")
    for troca in c["trocas"]:
        assert texto(c).count(troca["pergunta"]) >= 1
    assert treinados(c).count("<tool_call>") == 2


def test_troca_que_nunca_passa_ainda_derruba_a_conversa():
    assert gerar(["consulta"], FalhaNoComeco(gc.TENTATIVAS * gc.TENTATIVAS_POR_TROCA)) is None
    assert gerar(["consulta"], FalhaNoComeco(gc.TENTATIVAS * (gc.TENTATIVAS_POR_TROCA - 1))) is not None


def test_resposta_repetida_demais_na_geracao_e_pedida_de_novo():
    n = {"v": 0}

    def aceita(r):
        n["v"] += 1
        return n["v"] > 1

    assert gc.montar_conversa(CENARIO, ["consulta"], Professor(), random.Random(1), aceita=aceita)
    assert n["v"] >= 2
    assert gc.montar_conversa(CENARIO, ["consulta"], Professor(), random.Random(1), aceita=lambda r: False) is None


def test_limites_de_repeticao_crescem_com_o_tamanho_da_geracao():
    pequeno, perguntas = gc.filtros(50)
    assert (pequeno.limite, pequeno.iguais_ate, perguntas.limite) == (30, 1, 6)
    grande, perguntas = gc.filtros(4800)
    assert (grande.limite, grande.iguais_ate, perguntas.limite) == (240, 8, 320)
    assert perguntas.iguais_ate == 8 and perguntas.palavras == 2


def test_frase_identica_pode_repetir_ate_o_limite_proprio():
    filtro = gc.Repeticao(limite=30, iguais_ate=2)
    longa = "Em outubro você gastou trezentos reais com lazer e nada mais que isso."
    for _ in range(2):
        assert filtro.aceita([longa])
        filtro.usar([longa])
    assert not filtro.aceita([longa])


def test_frase_curta_de_rotina_nao_conta_no_comeco():
    filtro = gc.Repeticao(limite=1, iguais_ate=5, curta=8)
    filtro.usar(["O app não mostra essa informação aí."])
    assert filtro.aceita(["O app não mostra essa informação ainda."])
    longa = "O app não mostra esse tipo de informação para ninguém por enquanto, tá?"
    filtro.usar([longa])
    assert not filtro.aceita(["O app não mostra o rendimento de nenhum investimento seu por aqui."])


def test_sem_o_parametro_frase_curta_continua_contando_no_comeco():
    filtro = gc.Repeticao(limite=1)
    filtro.usar(["Em outubro foram R$ 1."])
    assert not filtro.aceita(["Em outubro foram R$ 2."])


def test_conversa_lenta_nao_segura_as_outras(tmp_path, monkeypatch):
    cenarios = tmp_path / "cenarios.jsonl"
    cenarios.write_text(json.dumps(CENARIO, ensure_ascii=False) + "\n", encoding="utf-8")
    trava, muitas, n, esperou = threading.Lock(), threading.Event(), {"v": 0}, {}

    def falsa(cenario, tipos, professor, rnd, aceita=None, abre=None):
        with trava:
            n["v"] += 1
            eu = n["v"]
        if eu == 1:
            esperou["ok"] = muitas.wait(5)
        elif eu >= 20:
            muitas.set()
        return {"cenario": 0, "perfil": "x", "hoje": "2026-11-20", "partes": [],
                "trocas": [{"tipo": "leve", "pergunta": "p%d" % eu, "chamada": None, "resposta": "resposta número %d" % eu,
                            "dados": None}]}

    monkeypatch.setattr(gc, "montar_conversa", falsa)
    gc.gerar(cenarios, tmp_path / "c.jsonl", 25, Professor(), workers=3, log=lambda s: None)
    assert esperou["ok"], "as outras conversas ficaram paradas esperando a lenta"
    assert len((tmp_path / "c.jsonl").read_text(encoding="utf-8").splitlines()) == 25


# ---------------------------------------------------------------- antes da geração completa: falhas que jogavam trabalho fora

def test_gasto_usa_frase_pronta_sem_chamar_o_professor():
    papeis = []

    def professor(pedido, seed):
        papeis.append(pedido.papel)
        return Professor()(pedido, seed)

    c = gc.montar_conversa(CENARIO, ["gasto"], professor, random.Random(1))
    assert c["trocas"][0]["resposta"] in gc.FRASES_DE_GASTO and set(papeis) == {"pessoa"}
    assert c["trocas"][0]["resposta"] in treinados(c)


def test_frases_de_gasto_sao_variadas_e_pedem_para_conferir():
    assert len(gc.FRASES_DE_GASTO) >= 16 and len(set(gc.FRASES_DE_GASTO)) == len(gc.FRASES_DE_GASTO)
    for frase in gc.FRASES_DE_GASTO:
        assert re.search(r"confir|confer|salvar|revise|olh", frase, re.IGNORECASE), frase
        # não afirma que salvou, não pergunta, não julga o gasto
        assert not re.search(r"\?|registrei|salvei|foi salvo|fatura|limite|or[cç]amento", frase, re.IGNORECASE), frase
        assert len(frase.split()) <= 12, frase


def test_dado_vazio_chega_ao_professor():
    vistos = []

    def professor(pedido, seed):
        if pedido.papel == "assistente" and pedido.chamada:
            vistos.append(pedido.usuario)
            return pedido.chamada["resultado"]["frase"]
        return Professor()(pedido, seed)

    so_vazias = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] == "metas"])
    for semente in range(8):
        gc.montar_conversa(so_vazias, ["sem_dado"], professor, random.Random(semente))
    assert vistos and all("Você não tem metas cadastradas." in v and "RESUMO (valores" not in v for v in vistos)


@pytest.mark.parametrize("fala", [
    "Se você tem o dinheiro, tanto faz pagar à vista ou parcelar.",
    "A regra divide o que se ganha em três partes. Você já pensou em testar?",
    "Quando você tem uma reserva, imprevistos pesam menos.",
])
def test_conselho_geral_com_se_voce_tem_continua_valendo(fala):
    assert gerar(["geral"], Professor(assistente=lambda p: fala)) is not None


@pytest.mark.parametrize("resposta", [
    "Se não pagar a fatura inteira, o que falta vira dívida.",
    "Para essa meta falta pouco.",
    "É um erro comum parcelar tudo.",
])
def test_falta_e_erro_sao_palavras_normais(resposta):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, livre=True) is None


@pytest.mark.parametrize("resposta", ["O retorno foi FALTA periodo.", "Deu ERRO na consulta."])
def test_palavra_interna_da_ferramenta_continua_recusada(resposta):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, livre=True) == "bastidor"


def test_dizer_que_o_app_nao_tem_por_isso_continua_valendo():
    fala = "Isso eu não sei, porque o app não tem essa informação."
    assert gerar(["leve"], Professor(assistente=lambda p: fala)) is not None


def test_instrucoes_de_continuacao_e_de_simulacao():
    vistos = {}

    def professor(pedido, seed):
        if pedido.papel == "assistente":
            vistos.setdefault((pedido.tipo, (pedido.chamada or {}).get("f")), pedido.usuario)
        return Professor()(pedido, seed)

    so_simular = dict(CENARIO, chamadas=[c for c in CENARIO["chamadas"] if c["f"] == "simular"])
    gc.montar_conversa(so_simular, ["consulta", "acompanhamento"], professor, random.Random(1))
    assert "iria" in vistos[("consulta", "simular")]
    assert 'não use "porque"' in vistos[("acompanhamento", None)]


# ---------------------------------------------------------------- erros lidos na medição de 200 conversas

@pytest.mark.parametrize("resposta,motivo", [
    ("Entendi, tudo bem. Vou te ligar assim que puder.", "promessa"),
    ("Você quer ver o desgaste por categoria?", "portugues"),
    ("Deseja criar uma meta para esse categoria?", "portugues"),
    ("Sugiro que você separa um valor assim que receber.", "portugues"),
    ("A inflação faz com que o dinheiro perdendo poder de compra.", "portugues"),
    ("Em maio, o Lazer gastou R$ 20.", "sujeito"),
    ("A categoria Comida gastou pouco.", "sujeito"),
])
def test_erros_da_medicao_sao_recusados(resposta, motivo):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, nomes=["Lazer", "Comida"], livre=True) == motivo


@pytest.mark.parametrize("resposta", [
    "Sugiro que você separe um valor assim que receber.",
    "Com Lazer você gastou pouco.",
    "Isso gera desgastes no orçamento.",
])
def test_frases_parecidas_com_os_erros_da_medicao_continuam_valendo(resposta):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, nomes=["Lazer", "Comida"], livre=True) is None


@pytest.mark.parametrize("tipo,fala", [
    ("consulta", "Em outubro foram R$ 320 em Lazer. Veja clicando em Relatório."),
    ("resumo", "Em novembro você gastou R$ 900. Selecione o mês para ver mais."),
    ("consulta", "Em outubro foram R$ 320 em Lazer, ainda dentro da meta."),
    ("resumo", "Em novembro você gastou R$ 900. Quer ajustar a meta de compras?"),
])
def test_tela_e_meta_inventadas_sao_recusadas(tipo, fala):
    assert gerar([tipo], Professor(assistente=lambda p: fala)) is None


def test_meta_vale_quando_o_dado_fala_de_meta():
    com_meta = dict(CENARIO, chamadas=[chamada("metas", {}, fato(
        "Metas: a meta Moto tem R$ 300.", [("Moto", "reais", "300")]))])
    fala = Professor(assistente=lambda p: "A meta Moto tem R$ 300.")
    assert gc.montar_conversa(com_meta, ["consulta"], fala, random.Random(1)) is not None


@pytest.mark.parametrize("mensagem,vale", [
    ("e como foi os ultimos 3 meses?", False),
    ("quanto gastei em maio?", False),
    ("e o lazer?", False),
    ("e a fatura do nubank", False),
    ("e as metas?", False),
    ("por que isso?", True),
    ("isso é muito?", True),
    ("o que eu faço entao?", True),
])
def test_explicacao_nao_aceita_pergunta_nova_sem_consulta(mensagem, vale):
    def pessoa(pedido):
        return mensagem if pedido.tipo == "acompanhamento" else mensagem_padrao(pedido)

    mensagem_padrao = Professor().pessoa
    so_uma = dict(CENARIO, chamadas=CENARIO["chamadas"][:1])  # sem chamada vizinha: a continuação é uma explicação
    c = gc.montar_conversa(so_uma, ["consulta", "acompanhamento"], Professor(pessoa=pessoa), random.Random(1))
    assert (c is not None) is vale


def test_o_exemplo_que_virava_bordao_saiu():
    assert not any("mais uma coisa" in e for e in gc.EXEMPLOS)


@pytest.mark.parametrize("tipo,pergunta,fala", [
    ("consulta", "me diz quanto foi lazer mes passado", "Quer saber do Lazer? Em outubro foram R$ 320 em Lazer."),
    ("leve", "essa grana é boa, e o futebol?", "Essa grana é boa, né? E aí, como tá o futebol?"),
    ("leve", "e aí, tudo bem?", "E aí, tudo bem?"),
])
def test_resposta_que_devolve_a_pergunta_e_recusada(tipo, pergunta, fala):
    base = Professor().pessoa
    professor = Professor(pessoa=lambda p: pergunta if tipo == "leve" else base(p), assistente=lambda p: fala)
    assert gerar([tipo], professor) is None


@pytest.mark.parametrize("tipo,fala", [
    ("leve", "Que filme foi esse?"),
    ("leve", "Oi! Como posso ajudar?"),
    ("consulta", "Em outubro foram R$ 320 em Lazer. Quer ver outro mês?"),
])
def test_pergunta_propria_continua_valendo(tipo, fala):
    assert gerar([tipo], Professor(assistente=lambda p: fala)) is not None


@pytest.mark.parametrize("resposta", ["Nosso balanço mostra R$ 900.", "Você perguntou por quê, e não há dados."])
def test_falar_em_nosso_ou_repetir_que_a_pessoa_perguntou_e_recusado(resposta):
    assert gc.avaliar(resposta, DADO, "2026-11", 2026, livre=True) == "pessoa"

