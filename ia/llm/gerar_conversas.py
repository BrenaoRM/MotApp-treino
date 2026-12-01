"""Gera conversas do contrato 5: o app já calculou os números (cenarios5.jsonl) e o professor escreve as falas.

As chamadas de função e os resultados vêm prontos de cada cenário; o professor faz o papel da pessoa e o texto da
assistente, e um juiz dá nota. Só entra no treino a conversa em que toda frase com número é comprovada.

    python gerar_conversas.py --quantas 50 --saida dados/gerados/conversas5_amostra.jsonl   (retomável)
    python gerar_conversas.py --amostra dados/gerados/conversas5_amostra.jsonl > amostra.md

Cada linha: {"id", "cenario", "perfil", "trocas": [...], "partes": [[texto, treinar], ...]}.
"""
import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import contrato5
import gerar_planos as gp
import gerar_respostas as gr
import verificador

AQUI = Path(__file__).resolve().parent
GERADOS = AQUI / "dados" / "gerados"
CENARIOS = GERADOS / "cenarios5.jsonl"
ESTILO_HUMANO = AQUI / "teste" / "conversas_estilo.jsonl"

TIPOS = ["consulta", "acompanhamento", "resumo", "geral", "leve", "falta", "gasto", "sem_dado"]
# volumes do plano (§5.2), em trocas
PESOS = [5000, 2500, 2000, 1500, 800, 2000, 500, 600]
TAMANHOS = ([1, 2, 3, 4, 5, 6], [25, 25, 20, 15, 10, 5])
MAX_RESPOSTA = 600
# uma troca que falha é refeita sozinha; descartar a conversa inteira fazia as longas quase sumirem
TENTATIVAS_POR_TROCA = 6
# o app só mostra o cartão de confirmação: o professor escrevia "você confirmou?", então estas frases são do script
FRASES_DE_GASTO = (
    "Confira os dados e toque em salvar.", "Veja se está certo e toque em salvar.", "Dá uma conferida antes de salvar.",
    "Pode conferir e salvar.", "Montei o lançamento; confira antes de salvar.", "Confira o valor e a categoria.",
    "Está pronto para você conferir.", "Revise o lançamento e toque em salvar.", "Olha se está tudo certo e confirme.",
    "Só falta você conferir e salvar.", "Preparei o cartão; é só conferir.", "Confirme os dados para salvar.",
    "Confere aí e toque em salvar.", "Anote conferido: toque em salvar.", "Antes de salvar, confira os dados.",
    "Se estiver certo, é só salvar.", "Dá uma olhada e confirme o lançamento.", "Pronto para conferir e salvar.",
)
# o professor roda com 2.048 tokens por conversa em paralelo: o que vai no prompt é cortado
DADO_PARA_O_JUIZ = 900
SEM_APROVAR_ANTES_DE_PARAR = 400
FALAS_NO_PROMPT = 8
FALAS_COM_DADOS = 3
TENTATIVAS = 3

_BASTIDOR = re.compile(
    r"\*\*|<|\bfun[cç][aã]o|\bfun[cç][oõ]es|\bferramenta|\b(no|do|pelo|segundo o|conforme o) resumo\b|\bfatos?\b"
    r"|conforme os dados|\bresultados?\b|(?-i:\bFALTA\b|\bERRO\b)|\bjson\b|\bcomo (uma )?(ia|intelig[eê]ncia artificial)\b", re.IGNORECASE)
_NUMERO = re.compile(r"[0-9]+(?:\.[0-9]{3})*(?:,[0-9]+)?")
# palavras que comparam com algo; só valem se o que foi consultado falar disso
_AFIRMA = re.compile(r"\b(costum\w*|habitual|usual|normal|padr[aã]o|m[eé]dia|esperado|previsto|limite|or[cç]amento|reserva)\b",
                     re.IGNORECASE)
# quem pergunta um número não pediu conselho: junto com ele vinham as invenções
_CONSELHO = re.compile(r"\b(pense|considere|recomendo|se quiser, posso|aproveite|lembre|continue|foque|revise|priorize"
                       r"|[eé] importante|vale a pena|talvez seja|voc[eê] pode (revisar|ajustar|considerar|acompanhar|priorizar)"
                       r"|n[aã]o (precisa|se preocup)\w*|acompanhe|tente|evite|mantenha|n[aã]o esque[cç]a)\b", re.IGNORECASE)
_COMPARACAO = re.compile(r"\b(maior|menor|mais|menos)\b[^.!?]{0,30}\bque\b", re.IGNORECASE)
_HA_COMPARACAO = re.compile(r"a mais|a menos|acima|abaixo|maior|menor|mais que|menos que|mais do que|menos do que", re.IGNORECASE)
_APOIO = (("reserva", r"reserva"), ("m", r"m[eé]dia"), ("limite", r"or[cç]amento|limite|estourado"), ("or", r"or[cç]amento|limite|estourado"),
          ("esperado", r"previs|estimativa"), ("previsto", r"previs|estimativa"), ("", r"padr[aã]o|costume|comum|t[ií]pico"))
_LINGUA = re.compile(r"\b(um|uma|o|esse|este) afazeres\b|\bafaz(?!eres?\b)\w*|\bdesgaste\b|\bque voc[eê] separa\b"
                     r"|\b(esse|este|nesse|neste) (categoria|fatura|meta|tarefa|reserva)\b|\bfaz com que [^.]{0,30}\bperdendo\b",
                     re.IGNORECASE)
_CADA = re.compile(r"\bcada(?: um| uma)?(?=[\s]*[.,;!?]|$)", re.IGNORECASE)
_USO_DO_APP = re.compile(r"\b(acess[ea] o app|no app\b|do app\b|v[aá] (para|em|na|no)\b|na se[cç][aã]o|se[cç][aã]o de|na aba|na tela|clic\w+|selecion\w+|no menu\b|bot[aã]o\b)",
                         re.IGNORECASE)
_TEMPO_PASSADO = re.compile(r"m[eê]s passado|(este|esse|neste|nesse) m[eê]s|no per[ií]odo|foram (aplicados|cobrados)"
                            r"|\bem (janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\b",
                            re.IGNORECASE)
# concordar com o que a pessoa achou ("está lá em cima") sem um dado que diga isso
_AVALIA = re.compile(r"\b(l[aá] em cima|est[aá] (muito )?(alto|alta|baixo|baixa|caro|cara|barato|barata))\b", re.IGNORECASE)
_INGLES = re.compile(r"\b(else|anything|something|the|and|you|your|please|sorry|thanks|however|also)\b", re.IGNORECASE)
_TERCEIRA_PESSOA = re.compile(r"\ba pessoa\b|\bo usu[aá]rio\b|\bnoss[oa]s?\b|\bvoc[eê] perguntou\b", re.IGNORECASE)
# o app não manda aviso, lembrete nem arquivo pelo chat
_PROMESSA = re.compile(r"(?<!n[aã]o )\b(vou|irei|posso) (te |lhe )?(avisar|lembrar|notificar|enviar|mandar|ligar)\b"
                       r"|\bque eu (te |lhe )?(avise|lembre|notifique|envie|mande)\b|\b(avisarei|lembrarei|enviarei)\b|\bte aviso\b",
                       re.IGNORECASE)
# metas só aparecem quando o dado fala delas; "dentro da meta" e "a meta de compras" eram inventadas
_META = re.compile(r"\bmetas?\b", re.IGNORECASE)
# numa explicação não há consulta: período ou assunto novo na mensagem pediria uma, e a IA respondia sem consultar
_PEDE_OUTRO = re.compile(r"\b(mes|meses|ano|semana|ontem|hoje|ultimos|janeiro|fevereiro|marco|abril|maio|junho|julho|agosto"
                         r"|setembro|outubro|novembro|dezembro|fatura|cartao|cartoes|metas?|orcamentos?|salario|saldo|agenda"
                         r"|parcelas?|parceladas?|investimentos?)\b")
_MOTIVO = re.compile(r"\bporque\b|\bpor causa\b|\bpor conta d|\bdevido a|\bem raz[aã]o d|\bpor fatores\b", re.IGNORECASE)
_NAO_MOSTRA_PORQUE = re.compile(r"\bn[aã]o (\w+ ){0,3}porque\b"
                               r"|\bporque (o app |ele |eu )?n[aã]o (tem|tenho|mostra|h[aá]|guarda|recebe|acessa|consigo)\b",
                               re.IGNORECASE)
_BORDAO = re.compile(r"\b(deseja|quer) ver mais detalhes", re.IGNORECASE)
_JA_ACONTECEU = re.compile(r"\b(economizou|caiu|reduziu|diminuiu|ficou)\b", re.IGNORECASE)
# numa conversa sem consulta, falar do que a pessoa tem ou fez é inventar
# "se você tem dinheiro" e "você já pensou?" são conselho, não afirmação sobre a pessoa
_SOBRE_A_PESSOA = re.compile(r"(?<!\bse )(?<!\bcaso )(?<!\bquando )\bvoc[eê] (j[aá](?! (pensou|considerou|conhece|ouviu|sabe|parou"
                             r"|testou|tentou))|tem|teve|est[aá]|[eé]|gastou|recebeu|pagou)(?!\w)", re.IGNORECASE)
_NAO_SABE = re.compile(r"n[aã]o (tem|tenho|consigo|mostra|informa|guarda|sei|d[aá])", re.IGNORECASE)
SEM_DADOS_DA_PESSOA = ("leve", "geral")
ASSUNTO_DO_RESUMO = {
    "Categorias em": "as categorias do mês", "Orçamentos": "os orçamentos", "Cartões": "os cartões",
    "Parcelas": "as compras parceladas", "Fixos": "as contas fixas dos próximos dias", "Metas": "as metas",
    "Investimentos": "os investimentos", "Fora do padrão": "gastos fora do padrão", "Afazeres": "os afazeres",
    "Para economizar": "como economizar",
}
_PERGUNTA_DE = {"periodo": r"per[ií]odo|qual m[eê]s|de quando|que m[eê]s|quais meses", "cartao": r"cart[aã]o",
                "percentual": r"quanto|percentual|porcent"}
_SEM_DADOS = re.compile(r"n[aã]o (encontrei|h[aá]|vi |tem|d[aá])|voc[eê] n[aã]o|^[A-ZÉ].{0,40}n[aã]o ", re.IGNORECASE)

CONHECIMENTO = {"ferramenta": "COMO_ECONOMIZAR", "periodo": None, "frase": "", "itens":
                [{"rotulo": None, "tipo": "numero", "valor": v} for v in ("50", "30", "20", "3", "6")]
                + [{"rotulo": None, "tipo": "porcento", "valor": v} for v in ("10", "20", "30", "50")]}

PERSONAS = {
    "estudante": "estudante com pouco dinheiro",
    "assalariado": "trabalha de carteira assinada",
    "autonomo": "trabalha por conta própria, com renda que varia",
    "familia": "cuida das contas da família",
    "endividado": "está apertado e preocupado com dívidas",
    "poupador": "gosta de guardar e investir",
    "pouco_uso": "acabou de começar a usar o app",
}
ESTILOS = ("tudo em minúsculas e sem acento", "com gíria e bem informal", "com pressa, abreviando e errando alguma letra",
           "com frases completas e educadas", "bem curto, poucas palavras")
# só o jeito de falar, sem assunto: o professor copiava o assunto dos exemplos
EXEMPLOS = (
    "oi, tudo certo por ai?", "valeu demais!", "pode ser mais claro?", "ta, entendi", "serio isso?", "po, nem sabia",
    "nossa", "hm entendi", "show, obrigado", "deixa eu ver",
)

SISTEMA_PESSOA = (
    "Você faz o papel de uma pessoa brasileira conversando com a assistente de um app de finanças no celular. Escreva "
    "só a próxima mensagem que a pessoa mandaria: natural, curta, em uma linha, do jeito pedido. Não responda, não "
    "explique, não use aspas.")
EXTRA_ASSISTENTE = (
    " Escreva só a sua próxima fala. Use só os números que aparecem no resumo, no resultado ou na mensagem da pessoa; "
    "não faça contas. Diga cada período como está escrito (o nome do mês, \"últimos 3 meses\", o ano em número) e cite "
    "o período na primeira frase com valor. Sem listas, sem markdown, sem falar de resumo, resultado, função ou dados "
    "internos. Fale com a pessoa (\"você\"), nunca em primeira pessoa sobre o dinheiro dela."
    " Não diga se um valor é alto, baixo, normal ou dentro do limite sem um dado que mostre isso, e não invente "
    "o motivo de um gasto. Chame cada item da agenda de tarefa. Se a pessoa afirmar algo que os dados não mostram, não "
    "concorde: diga o que os dados mostram.")
TAMANHOS_DE_FALA = ("Responda em uma frase.", "Responda em até duas frases.",
                    "Responda em uma frase e, se fizer sentido, termine com uma pergunta curta e específica.",
                    "Responda direto, como numa conversa, em uma ou duas frases.")
# medido em falas da primeira amostra classificadas à mão: reprovou 12 de 15 erradas e aprovou 16 de 18 certas
SISTEMA_JUIZ = (
    "Você confere uma resposta de uma assistente de finanças. Responda NAO se a resposta: não responde ao que a pessoa "
    "perguntou; troca o sentido de um dado (ganho por gasto, outro período, outra categoria, sobra por falta); ou "
    "afirma qualquer coisa que os dados não mostram (causa, comparação, conselho com número, fato novo). Responda SIM "
    "só se tudo nela estiver nos dados e responder à pergunta. Responda com uma palavra: SIM ou NAO.")
CONFERIDAS = ("consulta", "acompanhamento", "resumo", "sem_dado", "falta_resposta", "geral")
_EXTRA_PREMISSA = (" Responda NAO também se a resposta concordar com uma afirmação da pessoa que os dados não mostram "
                   "(por exemplo, que um valor está alto ou baixo).")
SISTEMA_JUIZ = SISTEMA_JUIZ.replace(" Responda SIM só", _EXTRA_PREMISSA + " Responda SIM só")
# com a ficha do assunto: reprovou 6 de 7 erradas e aprovou 7 de 7 certas (sem ficha, só metade das erradas)
SISTEMA_JUIZ_GERAL = (
    "Você confere uma resposta de uma assistente de finanças a uma dúvida geral. Os PONTOS são o que se sabe sobre o "
    "assunto. Responda NAO se a resposta contradiz os pontos, afirma algo que eles não sustentam, fala de fatos da vida "
    "da pessoa que ela não disse, ou não responde à pergunta. Responda SIM se for compatível com os pontos e responder. "
    "Responda com uma palavra: SIM ou NAO.")

# o que se pode afirmar em cada dúvida geral: sem isto o professor inventava (juros "do mês passado", regras erradas)
FICHAS = {
    "reserva de emergência": "É um dinheiro guardado para imprevistos.\nA referência comum é de 3 a 6 meses de gastos.\n"
        "Deve ficar onde dá para resgatar rápido e com pouco risco.\nDá para começar com pouco, todo mês.",
    "juros do cartão": "Os juros aparecem quando a fatura não é paga inteira até o vencimento: o que falta vira dívida.\n"
        "Essa dívida (rotativo ou parcelamento da fatura) é das mais caras que existem.\n"
        "A taxa varia de banco para banco e está na fatura ou no contrato.\nPagar a fatura inteira evita os juros.",
    "parcelar ou pagar à vista": "Sem juros na parcela e com o dinheiro disponível, tanto faz; com juros, à vista sai mais barato.\n"
        "À vista às vezes dá desconto.\nA parcela compromete a renda dos próximos meses.",
    "inflação": "Inflação é o aumento geral dos preços com o tempo.\nCom ela o mesmo dinheiro compra menos.\n"
        "Dinheiro parado perde poder de compra.\nVale comparar preços e rever o orçamento de vez em quando.",
    "a regra 50/30/20": "É uma forma de dividir o que se ganha: 50% para necessidades, 30% para desejos e 20% para guardar ou "
        "pagar dívidas.\nÉ uma referência e pode ser ajustada à realidade de cada um.\n"
        "Necessidades são moradia, comida, contas e transporte.",
    "como começar a guardar dinheiro": "Separar um valor assim que receber, antes de gastar.\nComeçar pequeno e aumentar aos "
        "poucos.\nTer um objetivo ajuda a manter o hábito.\nPrimeiro juntar uma reserva para imprevistos.",
    "como sair das dívidas": "Listar tudo o que se deve.\nPriorizar as dívidas com juros mais altos.\n"
        "Negociar com o credor.\nEvitar dívidas novas enquanto paga.",
    "onde deixar o dinheiro guardado (sem indicar produto específico)": "A reserva pede resgate rápido e pouco risco.\n"
        "Dinheiro de longo prazo pode aceitar mais risco.\nVale comparar rendimento, taxas e prazo de resgate.\n"
        "A assistente explica critérios e não indica produto, banco ou investimento.",
    "como não gastar por impulso": "Esperar um dia antes de comprar o que não estava planejado.\nFazer uma lista antes de "
        "comprar.\nDeixar o cartão fora dos apps de compra.\nCombinar um limite para gastos livres.",
}


@dataclass
class Pedido:
    """O que se pede ao professor: o texto do prompt e o contexto do que se espera."""
    papel: str  # "pessoa", "assistente" ou "juiz"
    sistema: str
    usuario: str
    tipo: str = ""
    chamada: dict = None
    falta: str = None  # parâmetro que a mensagem não pode dizer / que a pergunta deve pedir
    mes_atual: str = ""


# ---------------------------------------------------------------- o que a pessoa disse

def _n(texto):
    return gp.normalizar(texto)


def _nome_do_mes(mes):
    return _n(contrato5_meses()[int(mes[5:7]) - 1])


def contrato5_meses():
    return ["janeiro", "fevereiro", "março", "abril", "maio", "junho",
            "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]


def _mes_antes(mes):
    ano, m = int(mes[:4]), int(mes[5:7])
    return "%04d-%02d" % ((ano - 1, 12) if m == 1 else (ano, m - 1))


_EXTENSO = {"2": "dois", "3": "tres", "4": "quatro", "6": "seis", "12": "doze"}
_ALGUM_PERIODO = re.compile(
    r"\b(hoje|ontem|semana|mes|meses|ano|anos|passad\w*|anterior|ultim\w*|janeiro|fevereiro|marco|abril|maio|junho|julho"
    r"|agosto|setembro|outubro|novembro|dezembro|20\d\d|sempre|historico|desde|agora)\b")


def diz_o_dado(mensagem, campo, valor, mes_atual):
    """A mensagem diz o valor deste parâmetro?"""
    m = _n(mensagem)

    def tem(padrao):
        return re.search(padrao, m) is not None

    if campo in ("periodo", "mes", "comparar_com", "ate_mes"):
        if valor == "atual":
            return tem(r"\b(esse|este|neste|nesse|deste|desse|no|do) mes\b|\bmes atual\b|\bagora\b|\bate (aqui|agora)\b"
                       r"|\bmeu mes\b|\bo mes\b") or tem(r"\b%s\b" % _nome_do_mes(mes_atual))
        if valor == "anterior":
            return tem(r"passad|anterior|ultimo mes") or tem(r"\b%s\b" % _nome_do_mes(_mes_antes(mes_atual)))
        if valor == "proximo":
            return tem(r"proxim|que vem")
        if valor in ("hoje", "ontem"):
            return tem(r"\b%s\b" % valor)
        if valor == "semana":
            return tem(r"\bsemana\b") and not tem(r"semana passada|ultima semana")
        if valor == "semana_anterior":
            return tem(r"semana passada|ultima semana|semana anterior")
        if valor.startswith("ultimos_"):
            n = valor.split("_")[1]
            return tem(r"\b(%s|%s)\b" % (n, _EXTENSO.get(n, n))) and tem(r"mes|ultim")
        if valor == "ano":
            return tem(r"\bano\b") and not tem(r"ano passado|ano anterior")
        if valor == "ano_anterior":
            return tem(r"ano passado|ano anterior")
        if valor == "tudo":
            return tem(r"\btudo\b|sempre|historico|desde|todos os tempos|ate hoje|ao todo|no total")
        if re.fullmatch(r"\d{4}", valor):
            return tem(r"\b%s\b" % valor)
        if re.fullmatch(r"\d{4}-\d{2}", valor):
            if tem(r"\b%s\b" % _nome_do_mes(valor)):
                return True
            if valor == mes_atual:
                return diz_o_dado(mensagem, campo, "atual", mes_atual)
            return valor == _mes_antes(mes_atual) and tem(r"mes passado|ultimo mes")
        return False
    if campo in ("categoria", "texto", "descricao", "cartao"):
        alvo = _n(valor)
        return not alvo or alvo in m
    if campo in ("valor", "percentual", "dia", "ate_dia", "acima", "abaixo"):
        return tem(r"\b%s\b" % valor.split(".")[0])
    if campo == "pagamento":
        return tem({"debito": "debito", "credito": "credito", "dinheiro": "dinheiro|especie"}[valor])
    if campo == "dia_semana":
        return valor in m
    if campo == "medida":
        return valor == "total" or tem({"maior": r"maior|mais (caro|alto)|mais gast", "menor": r"menor|mais barato",
                                        "media": r"media", "quantidade": r"quantas|quantos|vezes|quantidade"}[valor])
    if campo == "agrupar":
        return tem({"categoria": r"categoria|onde|em que|no que|com o que|o que mais|divid|separad",
                    "nome": r"onde|lugar|loja|cada|quais|o que", "mes": r"por mes|cada mes|mes a mes|meses",
                    "dia": r"\bdias?\b", "pagamento": r"forma|pagamento|debito|credito|dinheiro", "dia_semana": r"semana",
                    "lancamento": r"quais|lista|lancamento|compras|o que|cada"}[valor])
    if campo == "tipo":
        return valor != "receita" or tem(r"receb|ganh|entr(ou|ada)|salario|renda|receita|vend|faturei")
    return True


def diz_algum(mensagem, campo, nomes):
    """A mensagem diz qualquer valor deste parâmetro (para quando ele tem de faltar)?"""
    m = _n(mensagem)
    if campo == "periodo":
        return _ALGUM_PERIODO.search(m) is not None
    if campo == "cartao":
        return any(_n(c) in m for c in nomes["cartoes"])
    if campo == "categoria":
        return any(_n(c) and _n(c) in m for c in nomes["gastos"])
    return re.search(r"\d", m) is not None


# o assunto de cada função: sem ele, o professor perguntava uma coisa e a consulta respondia outra
ASSUNTOS = {
    "consultar": r"gast|pag|compr|saiu|saida|receb|ganh|entr|quant|total|valor|despesa|maior|menor|foi|lanc|categoria|custou|torr",
    "como_economizar": r"econom|cortar|reduz|poupar|guardar|gastar menos|enxugar",
    "recorrentes": r"fix|assinatur|todo mes|mensa|recorrent",
    "metas": r"meta|objetivo|juntando|sonho",
    "investimentos": r"invest|aplica|rend|guardad|poupanca|cdb|tesouro|\bacoes\b",
    "cartoes": r"cart|fatura", "fatura": r"fatura|cart|boleto",
    "parcelas": r"parcel|prestac|financi|devendo",
    "orcamentos": r"orcament|limite|estour|planej",
    "agenda": r"agenda|afazer|tarefa|lembr|compromisso|fazer|pagar|pendente",
    "saldo": r"saldo|sobr|junt|acumul|guard|no total",
    "poupanca": r"sobr|poup|guard|econom|falt|saldo|juntei",
    "projecao_mes": r"fim do mes|final do mes|terminar|fechar|vou chegar|previs|ate o fim",
    "resumo_do_mes": r"resumo|resumir|como (ta|esta|foi|anda)|geral|panorama|visao",
    "atipicos": r"fora|estranh|diferente|anormal|atipic|esquisit|alto|suspeit",
    "explicar_mudanca": r"por que|porque|\bpq\b|mud|diferenc|aument|subi|caiu|mais que|menos que|a mais|a menos",
    "divergencias": r"fora|diferente|normal|fugi|media|acima|abaixo|costume",
    "posso_gastar": r"posso|cabe|da pra|consigo|rola|tranquilo|aguent|se eu",
    "simular": r"cort|reduz|diminu|se eu|economiz",
}


def mensagem_serve(mensagem, chamada, mes_atual, so=None):
    """
    A mensagem diz tudo o que a chamada usa e é sobre o assunto dela. [so] = numa continuação, só estes parâmetros
    precisam ser ditos (o assunto já vem da conversa).
    """
    assunto = ASSUNTOS.get(chamada["f"])
    if chamada["f"] == "consultar":
        m, receita = _n(mensagem), chamada["args"].get("tipo") == "receita"
        if not receita and "categoria" not in chamada["args"] and re.search(r"\b(recebi|recebeu|ganhei|ganhou|entrou)\b", m):
            return False
        if receita and re.search(r"\b(gastei|gastou|paguei|comprei)\b", m):
            return False
    if so is None and assunto and "cartao" not in chamada["args"] and not re.search(assunto, _n(mensagem)):
        return False
    return all(diz_o_dado(mensagem, k, v, mes_atual) for k, v in chamada["args"].items() if so is None or k in so)


# ---------------------------------------------------------------- o que a assistente disse

def avaliar(resposta, citaveis, mes_atual, ano, obrigatorio=None, nomes=(), livre=False):
    """
    None se aprovada; senão o motivo. [obrigatorio] = resultado de que a resposta precisa citar um número; uma categoria
    de [nomes] só pode ser citada se ele a trouxer. [livre] = conversa sem dados (pode falar em "orçamento" à vontade).
    """
    if not resposta or len(resposta) > MAX_RESPOSTA:
        return "tamanho"
    if _BASTIDOR.search(resposta):
        return "bastidor"
    if _LINGUA.search(resposta):
        return "portugues"
    trazido = " ".join(f["frase"] for f in ([obrigatorio] if obrigatorio else citaveis))
    if _CADA.search(resposta) and "cada" not in trazido.lower():
        return "cada"
    if _AVALIA.search(resposta) and not _AVALIA.search(trazido):
        return "afirmacao"
    if any(m.group(0).lower() not in trazido.lower() for m in _INGLES.finditer(resposta)):
        return "ingles"
    if any(re.search(r"\b(o|a|os|as) (categoria )?\"?%s\"? (n[aã]o |s[oó] )?gast(ou|aram)\b" % re.escape(n), resposta, re.IGNORECASE)
           for n in nomes):
        return "sujeito"
    if _TERCEIRA_PESSOA.search(resposta):
        return "pessoa"
    if _PROMESSA.search(resposta):
        return "promessa"
    if gr.tem_valor_por_extenso(resposta):
        return "extenso"
    if gr._PRIMEIRA_PESSOA.search(resposta):
        return "pessoa"
    periodo, com_numero = None, []
    for frase in verificador.frases(resposta):
        if not any(c.isdigit() for c in frase):
            continue
        ok, periodo = verificador.verificar_frase(frase, citaveis, periodo, mes_atual, ano)
        if not ok:
            return "verificador"
        com_numero.append(frase)
    if not livre:
        apoio = obrigatorio["frase"] if obrigatorio else " ".join(f["frase"] for f in citaveis)
        for m in _AFIRMA.finditer(resposta):
            familia = next(v for k, v in _APOIO if m.group(1).lower().startswith(k))
            if not re.search(familia, apoio, re.IGNORECASE):
                return "afirmacao"
        if obrigatorio and _COMPARACAO.search(resposta) and not _HA_COMPARACAO.search(apoio):
            return "afirmacao"
    if obrigatorio:
        dita, trazida = " %s " % _n(resposta), " %s " % _n(obrigatorio["frase"])
        for nome in nomes:
            chave = " %s " % _n(nome)
            if chave.strip() and nome != "Outros" and chave in dita and chave not in trazida:
                return "categoria"
    if obrigatorio and obrigatorio["itens"] and not verificador.fatos_citados(com_numero, [obrigatorio], mes_atual, ano):
        return "sem_numero"
    return None


class Repeticao:
    """
    Recusa resposta repetida além de [iguais_ate] vezes ou com um começo usado [limite] vezes; perguntas curtas podem
    repetir. Frases de até [curta] palavras são de rotina: não contam no começo e se repetem até [limite] vezes.
    """

    def __init__(self, limite=30, palavras=4, iguais_ate=1, curta=0):
        self.limite, self.palavras, self.iguais_ate, self.curta = limite, palavras, iguais_ate, curta
        self.iguais, self.comecos = Counter(), Counter()

    def _contam(self, respostas):
        for r in respostas:
            palavras = _n(r).split()
            if not (r.strip().endswith("?") and len(palavras) <= 6):
                comeco = None if len(palavras) <= self.curta else " ".join(palavras[:self.palavras])
                yield " ".join(palavras), comeco

    def aceita(self, respostas):
        return all(self.iguais[inteira] < (self.limite if comeco is None else self.iguais_ate)
                   and (comeco is None or self.comecos[comeco] < self.limite)
                   for inteira, comeco in self._contam(respostas))

    def usar(self, respostas):
        for inteira, comeco in self._contam(respostas):
            self.iguais[inteira] += 1
            if comeco is not None:
                self.comecos[comeco] += 1


def filtros(quantas):
    """Os limites de respostas e de primeiras perguntas para uma geração desse tamanho."""
    iguais = max(1, quantas // 600)
    return (Repeticao(limite=max(30, quantas // 20), iguais_ate=iguais, curta=8),
            Repeticao(limite=max(6, quantas // 15), palavras=2, iguais_ate=iguais))


# ---------------------------------------------------------------- descrição das chamadas para o professor

def _periodo_em_palavras(v, mes_atual):
    fixos = {"atual": "este mês", "anterior": "o mês passado", "proximo": "o mês que vem", "hoje": "hoje", "ontem": "ontem",
             "semana": "esta semana", "semana_anterior": "a semana passada", "ano": "este ano",
             "ano_anterior": "o ano passado", "tudo": "todo o histórico"}
    if v in fixos:
        return fixos[v]
    if v.startswith("ultimos_"):
        return "os últimos %s meses" % v.split("_")[1]
    if re.fullmatch(r"\d{4}-\d{2}", v):
        nome = contrato5_meses()[int(v[5:7]) - 1]
        return nome if v[:4] == mes_atual[:4] else "%s de %s" % (nome, v[:4])
    return "o ano de " + v


_ASSUNTO = {
    "consultar": "quanto gastou (ou recebeu)", "poupanca": "quanto sobrou", "atipicos": "se teve gasto fora do padrão",
    "explicar_mudanca": "por que o gasto mudou em relação ao mês anterior", "fatura": "a fatura do cartão",
    "cartoes": "como estão os cartões", "parcelas": "as compras parceladas", "divergencias": "o que fugiu do normal",
    "projecao_mes": "como o mês vai terminar", "resumo_do_mes": "um resumo do mês", "como_economizar": "como economizar",
    "orcamentos": "os orçamentos", "recorrentes": "as contas e ganhos fixos", "metas": "as metas",
    "investimentos": "os investimentos", "agenda": "os afazeres da agenda", "saldo": "o saldo desde o começo",
    "posso_gastar": "se pode fazer um gasto", "simular": "o efeito de cortar parte de uma categoria",
    "registrar_gasto": "anotar um gasto que acabou de fazer",
}
_DETALHE = {
    "periodo": "o período: %s", "mes": "o mês: %s", "comparar_com": "comparando com %s", "ate_mes": "até %s",
    "categoria": "a categoria: %s", "texto": "o lugar ou item: %s", "cartao": "o cartão: %s", "valor": "o valor: %s reais",
    "percentual": "o corte: %s%%", "dia": "do dia %s", "ate_dia": "até o dia %s", "dia_semana": "só às %s",
    "pagamento": "pago no %s", "acima": "acima de %s reais", "abaixo": "abaixo de %s reais", "tipo": "olhando as %ss",
    "descricao": "o que comprou: %s", "data": "quando: %s",
}
_MEDIDAS = {"maior": "o maior", "menor": "o menor", "media": "a média", "quantidade": "quantas vezes", "total": "o total"}


def descricao(chamada, mes_atual, sem=None):
    partes = [_ASSUNTO[chamada["f"]]]
    for k, v in chamada["args"].items():
        if k == sem:
            continue
        if k in ("periodo", "mes", "comparar_com", "ate_mes"):
            partes.append(_DETALHE[k] % _periodo_em_palavras(v, mes_atual))
        elif k == "agrupar":
            partes.append("separado por %s" % {"mes": "mês", "dia_semana": "dia da semana"}.get(v, v))
        elif k == "medida":
            partes.append("querendo saber " + _MEDIDAS[v])
        elif k in _DETALHE:
            partes.append(_DETALHE[k] % v)
    return "; ".join(partes)


# ---------------------------------------------------------------- montagem da conversa

_NUMEROS_DA_LINHA = re.compile(r"[0-9]+(?:\.[0-9]{3})*(?:,[0-9]+)?")


def secoes_do_resumo(resumo):
    """Cada assunto do resumo como um resultado à parte (linha e as que começam com "- " embaixo dela)."""
    blocos = []
    for linha in resumo["frase"].split("\n"):
        if linha.startswith("- ") and blocos:
            blocos[-1].append(linha)
        else:
            blocos.append([linha])
    secoes = []
    for bloco in blocos:
        if bloco[0].startswith(("RESUMO", "Hoje:", "Categorias: de ")):
            continue
        texto = "\n".join(bloco)
        numeros = set(_NUMEROS_DA_LINHA.findall(texto))
        secoes.append({"ferramenta": resumo["ferramenta"], "periodo": None, "frase": texto,
                       "itens": [i for i in resumo["itens"] if i["valor"] in numeros]})
    return secoes


class _Desiste(Exception):
    pass


def _exemplos(rnd):
    humanos = []
    if ESTILO_HUMANO.exists():
        humanos = [json.loads(l)["pessoa"] for l in ESTILO_HUMANO.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rnd.sample(humanos or list(EXEMPLOS), 3)


class _Conversa:
    # o que uma troca muda, para desfazer a que falhar
    ESTADO = ("partes", "citaveis", "dialogo", "trocas", "ditos", "respostas", "mensagens", "anterior", "ultimos_dados",
              "explicou", "dados_da_fala")

    def __init__(self, cenario, professor, rnd, aceita=None, abre=None):
        self.c, self.professor, self.rnd = cenario, professor, rnd
        # a geração diz se uma resposta, ou a primeira pergunta, já se repetiu demais
        self.aceita = aceita or (lambda resposta: True)
        self.abre = abre or (lambda pergunta: True)
        self.dados_da_fala = None
        self.mes, self.ano = cenario["mes_atual"], int(cenario["hoje"][:4])
        self.estilo = rnd.choice(ESTILOS)
        self.partes = [[contrato5.prefixo(cenario["resumo"]["frase"]), False]]
        self.citaveis = [cenario["resumo"], CONHECIMENTO]
        self.dialogo, self.trocas, self.anterior = [], [], None
        self.ditos, self.respostas, self.mensagens = [], [], set()
        self.ultimos_dados = None
        self.explicou = False
        self.tabela = cenario["chamadas"]

    def guardar(self):
        return {k: type(v)(v) if isinstance(v, (list, set)) else v for k, v in ((k, getattr(self, k)) for k in self.ESTADO)}

    def voltar(self, estado):
        for k, v in estado.items():
            setattr(self, k, v)

    def _pedir(self, pedido, valida):
        for _ in range(TENTATIVAS):
            texto = self.professor(pedido, self.rnd.randrange(2_000_000_000)).strip().strip('"“”').strip()
            if valida(texto):
                return texto
        raise _Desiste(pedido.tipo)

    def pessoa(self, tipo, querer, valida=lambda m: True, chamada=None, falta=None):
        usuario = ("Quem é: %s%s.\nJeito de escrever: %s.\n%sO que a pessoa quer agora: %s\nExemplos de jeito de falar "
                   "(não copie o assunto):\n- %s\nMensagem:" % (
                       PERSONAS[self.c["perfil"]], ", chamada " + self.c["nome"] if self.c["nome"] else "", self.estilo,
                       "Conversa até agora:\n%s\n" % "\n".join(self.dialogo[-FALAS_NO_PROMPT:]) if self.dialogo else "", querer,
                       "\n- ".join(_exemplos(self.rnd))))
        pedido = Pedido("pessoa", SISTEMA_PESSOA, usuario, tipo, chamada, falta, self.mes)
        copiadas = {_n(e) for e in EXEMPLOS}
        mensagem = self._pedir(pedido, lambda t: 0 < len(t) <= 200 and "\n" not in t
                               and _n(t) not in copiadas | self.mensagens and valida(t)
                               and (bool(self.trocas) or self.abre(t)))
        self.mensagens.add(_n(mensagem))
        self.partes.append([contrato5.turno_do_usuario(mensagem), False])
        numeros = _NUMERO.findall(mensagem)
        if numeros:
            dito = {"ferramenta": "CONSULTAR", "periodo": None, "frase": "", "itens": [
                {"rotulo": None, "tipo": t, "valor": n} for n in numeros for t in ("reais", "porcento", "numero")]}
            self.ditos.append(dito)
            self.citaveis.append(dito)
        self._dizer("Pessoa: " + mensagem)
        return mensagem

    def consultar(self, chamada, resultado):
        limpa = {"f": chamada["f"], "args": chamada["args"]}
        self.partes.append([contrato5.ABRE_RESPOSTA, False])
        self.partes.append([contrato5.turno_do_assistente("", [limpa])[len(contrato5.ABRE_RESPOSTA):], True])
        self.partes.append([contrato5.turno_dos_resultados([resultado["frase"]]), False])
        self.citaveis.append(resultado)
        self.ultimos_dados = resultado

    def _dizer(self, linha):
        self.dialogo.append(linha)

    def _juiz_aprova(self, pergunta, dados, resposta, sistema=None, rotulo="DADOS"):
        antes = "\n".join(self.dialogo[-3:-1])
        usuario = "%s%s:\n%s\n\nPERGUNTA DA PESSOA: %s\nRESPOSTA DA ASSISTENTE: %s" % (
            "CONVERSA ANTES:\n%s\n\n" % antes if antes else "", rotulo, dados[:DADO_PARA_O_JUIZ], pergunta, resposta)
        pedido = Pedido("juiz", sistema or SISTEMA_JUIZ, usuario, mes_atual=self.mes)
        veredito = self.professor(pedido, 1).strip().upper()
        return veredito.startswith("SIM")

    def _fora_do_consultado(self, resposta, obrigatorio):
        """Forma de pagamento ou cartão que a consulta não trouxe: vinham de uma troca anterior."""
        dita, trazida = " %s " % _n(resposta), " %s " % _n(obrigatorio["frase"])
        for m in re.finditer(r" (?:em|no) (dinheiro|debito|credito) ", dita):
            if m.group(1) not in trazida:
                return True
        return any(" %s " % _n(c) in dita and " %s " % _n(c) not in trazida for c in self.c["nomes"]["cartoes"])

    def _cita_nomes(self, resposta):
        nomes = self.c["nomes"]["gastos"] + self.c["nomes"]["ganhos"] + self.c["nomes"]["cartoes"]
        dita = " %s " % _n(resposta)
        return any(_n(n) and n != "Outros" and " %s " % _n(n) in dita for n in nomes)

    @staticmethod
    def _devolve(resposta, pergunta):
        """Começa com uma pergunta e segue adiante, ou só repete o começo do que a pessoa disse."""
        frases = re.split(r"(?<=[.!?])\s+", resposta.strip(), maxsplit=1)
        return frases[0].endswith("?") and (len(frases) > 1 or " ".join(_n(frases[0]).split()[:4]) in _n(pergunta))

    def assistente(self, tipo, instrucao, chamada=None, falta=None, obrigatorio=None, valida=lambda r: True,
                   sem_dados=False, ficha=None):
        # com um resultado em mãos, o professor vê só ele e o fim da conversa: o resto do resumo contaminava a fala
        sem_dados = sem_dados or tipo in SEM_DADOS_DA_PESSOA
        if chamada is not None and chamada["f"] == "simular":
            instrucao += ' É uma simulação: use "iria" e "ficaria", nunca como se já tivesse acontecido.'
        if obrigatorio:
            contexto, falas = "DADOS:\n%s\n" % obrigatorio["frase"], FALAS_COM_DADOS
        elif sem_dados:  # sem nada da pessoa à vista, não há o que misturar na fala
            contexto, falas = "PONTOS:\n%s\n" % ficha if ficha else "", FALAS_COM_DADOS
        else:
            contexto, falas = self.c["resumo"]["frase"] + "\n", FALAS_NO_PROMPT
        usuario = "Conversa:\n%s\n%s%s %s\nSua fala:" % (
            "\n".join(self.dialogo[-falas:]), contexto, instrucao, self.rnd.choice(TAMANHOS_DE_FALA))
        sistema = contrato5.carregar()["sistema"] + EXTRA_ASSISTENTE
        pedido = Pedido("assistente", sistema, usuario, tipo, chamada, falta, self.mes)
        # respondendo a uma consulta, os números vêm dela (e do que a pessoa disse), não de outra parte do resumo
        citaveis = [obrigatorio, CONHECIMENTO] + self.ditos if obrigatorio else (
            [CONHECIMENTO] + self.ditos if sem_dados else self.citaveis)
        nomes = self.c["nomes"]["gastos"] + self.c["nomes"]["ganhos"]
        aconselha = tipo in ("geral", "leve", "acompanhamento") and not obrigatorio or (
            chamada is not None and chamada["f"] in ("como_economizar", "simular"))
        conferido = obrigatorio or self.ultimos_dados or self.c["resumo"]
        pergunta = self.dialogo[-1][len("Pessoa: "):]

        def serve(t):
            if avaliar(t, citaveis, self.mes, self.ano, obrigatorio, nomes, livre=tipo in ("geral", "leve")) is not None:
                return False
            if not aconselha and _CONSELHO.search(t) or _BORDAO.search(t):
                return False
            if obrigatorio and self._fora_do_consultado(t, obrigatorio):
                return False
            if sem_dados and (self._cita_nomes(t) or _SOBRE_A_PESSOA.search(t) or _TEMPO_PASSADO.search(t)):
                return False
            if tipo != "leve" and tipo != "sem_dado" and _USO_DO_APP.search(t):
                return False
            if tipo != "geral" and _META.search(t) and not _META.search(conferido["frase"]):
                return False
            # só a dúvida geral explica causas; nas outras o "porque" era inventado
            if tipo != "geral" and _MOTIVO.search(_NAO_MOSTRA_PORQUE.sub("", t)):
                return False
            if chamada is not None and chamada["f"] == "simular" and _JA_ACONTECEU.search(t):
                return False
            if tipo != "falta" and self._devolve(t, pergunta):
                return False
            if self._parecida(t) or not valida(t) or not self.aceita(t):
                return False
            if ficha:
                return self._juiz_aprova(pergunta, ficha, t, SISTEMA_JUIZ_GERAL, "PONTOS")
            return tipo not in CONFERIDAS or self._juiz_aprova(pergunta, conferido["frase"], t)

        resposta = " ".join(self._pedir(pedido, serve).split())
        return self._falar(resposta, ficha or (conferido["frase"][:DADO_PARA_O_JUIZ] if tipo in CONFERIDAS else None))

    def _falar(self, resposta, dados):
        """Põe a fala da assistente na conversa; [dados] é o que a sustenta, mostrado na amostra."""
        self.respostas.append(_n(resposta))
        self.partes.append([contrato5.ABRE_RESPOSTA, False])
        self.partes.append([contrato5.turno_do_assistente(resposta)[len(contrato5.ABRE_RESPOSTA):], True])
        self._dizer("IA: " + resposta)
        self.dados_da_fala = dados
        return resposta

    def _parecida(self, resposta):
        """Quase a mesma fala, com os mesmos números (a continuação com outro valor não conta)."""
        nova = _n(resposta)
        return any(sorted(re.findall(r"\d+", nova)) == sorted(re.findall(r"\d+", antiga))
                   and difflib.SequenceMatcher(None, nova, antiga).ratio() >= 0.8 for antiga in self.respostas)

    def registrar(self, tipo, pergunta, chamada, resposta):
        self.trocas.append({"tipo": tipo, "pergunta": pergunta, "chamada": chamada, "resposta": resposta,
                            "dados": self.dados_da_fala})

    def escolher(self, filtro):
        candidatas = [x for x in self.tabela if filtro(x)]
        if not candidatas:
            raise _Desiste("sem chamada")
        # sorteia primeiro a função, para a "consultar" (muitas variantes) não abafar as outras
        funcao = self.rnd.choices(*zip(*[(f, 6 if f == "consultar" else 1) for f in sorted({x["f"] for x in candidatas})]))[0]
        return self.rnd.choice([x for x in candidatas if x["f"] == funcao])

    # ------------------------------------------------------------ tipos de troca

    @staticmethod
    def _tem_dados(x):
        return bool(x["resultado"]["itens"]) and not _SEM_DADOS.search(x["resultado"]["frase"].split("\n")[0])

    def consulta(self, tipo="consulta", chamada=None, so=None):
        x = chamada or self.escolher(lambda x: x["f"] != "registrar_gasto" and self._tem_dados(x))
        querer = "saber " + descricao(x, self.mes) + "."
        if tipo == "acompanhamento":
            querer = "continuar o assunto e " + querer + " Pode não repetir o que já foi dito."
        mensagem = self.pessoa(tipo, querer, lambda m: mensagem_serve(m, x, self.mes, so), chamada=x)
        self.consultar(x, x["resultado"])
        resposta = self.assistente(tipo, "Responda à pergunta com o resultado.", chamada=x, obrigatorio=x["resultado"])
        self.registrar(tipo, mensagem, {"f": x["f"], "args": x["args"]}, resposta)
        self.anterior = x

    def acompanhamento(self):
        if self.anterior is None:
            raise _Desiste("sem assunto")
        antes = self.anterior

        def vizinha(x):
            if x["f"] != antes["f"] or x["args"] == antes["args"] or not self._tem_dados(x):
                return False
            mudou = {k for k in set(x["args"]) | set(antes["args"]) if x["args"].get(k) != antes["args"].get(k)}
            return len(mudou) == 1 and mudou <= set(x["args"])

        ha_vizinha = any(vizinha(x) for x in self.tabela)
        if ha_vizinha and (self.explicou or self.rnd.random() < 0.85):
            x = self.escolher(vizinha)
            mudou = {k for k in x["args"] if x["args"][k] != antes["args"].get(k)}
            self.consulta("acompanhamento", x, mudou)
            return
        # uma explicação por conversa: em sequência elas só repetiam a mesma frase
        if self.explicou:
            self.consulta()
            return
        self.explicou = True
        nomes = [_n(n) for lista in self.c["nomes"].values() for n in lista if _n(n)]

        def so_comenta(m):
            dita = " %s " % _n(m)
            return not _PEDE_OUTRO.search(dita) and not any(" %s " % n in dita for n in nomes)

        mensagem = self.pessoa("acompanhamento", "perguntar algo sobre a última resposta (por quê, se é muito, o que fazer), "
                                                 "sem citar outro período, categoria ou assunto.", so_comenta)
        resposta = self.assistente(
            "acompanhamento", 'Responda sobre o que já foi dito, sem consultar de novo. Não explique causas e não use '
                              '"porque": se perguntarem o motivo, diga que os dados não mostram isso.')
        self.registrar("acompanhamento", mensagem, None, resposta)

    def resumo(self):
        secoes = secoes_do_resumo(self.c["resumo"])
        if not secoes:
            raise _Desiste("resumo vazio")
        secao = self.rnd.choice(secoes)
        assunto = next((v for k, v in ASSUNTO_DO_RESUMO.items() if secao["frase"].startswith(k)), "como está o mês")
        mensagem = self.pessoa("resumo", "perguntar sobre %s." % assunto)
        resposta = self.assistente("resumo", "Responda só ao que foi perguntado, com estes dados.", obrigatorio=secao)
        self.registrar("resumo", mensagem, None, resposta)

    def geral(self):
        assunto = self.rnd.choice(list(FICHAS))
        mensagem = self.pessoa("geral", "tirar uma dúvida ou pedir opinião sobre %s." % assunto)
        resposta = self.assistente(
            "geral", "Explique ou opine usando só os pontos acima, com as suas palavras, sem indicar produto, banco ou "
                     "investimento específico.", ficha=FICHAS[assunto])
        self.registrar("geral", mensagem, None, resposta)

    def leve(self):
        assunto = self.rnd.choice(["cumprimentar", "agradecer", "se despedir", "perguntar quem é você ou o que sabe fazer",
                                   "falar de um assunto fora de finanças (comida, filme, futebol, tempo)"])
        mensagem = self.pessoa("leve", assunto + ".")
        resposta = self.assistente("leve", "Responda em poucas palavras, sem números.",
                                   valida=lambda r: not any(c.isdigit() for c in r))
        self.registrar("leve", mensagem, None, resposta)

    def falta(self):
        nomes = self.c["nomes"]
        opcoes = {"consultar": "periodo", "simular": "percentual"}
        if len(nomes["cartoes"]) > 1:
            opcoes["fatura"] = "cartao"

        def serve(x):
            if x["f"] not in opcoes or not self._tem_dados(x) or opcoes[x["f"]] not in x["args"]:
                return False
            return x["f"] != "consultar" or set(x["args"]) <= {"periodo", "categoria", "texto"} and len(x["args"]) > 1

        x = self.escolher(serve)
        campo = opcoes[x["f"]]
        resto = [k for k in x["args"] if k != campo]
        primeira = self.pessoa(
            "falta", "saber %s. Não diga %s." % (descricao(x, self.mes, sem=campo), {
                "periodo": "de quando (nenhum período)", "cartao": "qual cartão", "percentual": "quanto quer cortar"}[campo]),
            lambda m: not diz_algum(m, campo, nomes) and mensagem_serve(m, x, self.mes, resto), chamada=x, falta=campo)
        incompleta = None
        if self.rnd.random() < 0.3:
            incompleta = {"f": x["f"], "args": {k: v for k, v in x["args"].items() if k != campo}}
            problema = contrato5.problema(incompleta, nomes["gastos"], nomes["ganhos"], nomes["cartoes"])
            self.consultar(incompleta, {"ferramenta": "PERGUNTAR", "periodo": None, "frase": problema, "itens": []})
        pergunta = self.assistente(
            "falta", "Falta saber %s. Pergunte só isso, em uma frase curta e sem números." % {
                "periodo": "o período", "cartao": "o cartão", "percentual": "quanto cortar"}[campo],
            chamada=x, falta=campo, valida=lambda r: r.endswith("?") and not any(c.isdigit() for c in r)
            and re.search(_PERGUNTA_DE[campo], r, re.IGNORECASE) is not None)
        self.registrar("falta", primeira, incompleta, pergunta)
        segunda = self.pessoa("falta_resposta", "responder só a pergunta: %s" % descricao(
            {"f": x["f"], "args": {campo: x["args"][campo]}}, self.mes).split("; ", 1)[1] + ".",
            lambda m: diz_o_dado(m, campo, x["args"][campo], self.mes), chamada=x)
        self.consultar(x, x["resultado"])
        resposta = self.assistente("falta_resposta", "Responda ao pedido com o resultado.", chamada=x,
                                   obrigatorio=x["resultado"])
        self.registrar("falta_resposta", segunda, {"f": x["f"], "args": x["args"]}, resposta)
        self.anterior = x

    def gasto(self):
        x = self.escolher(lambda x: x["f"] == "registrar_gasto")
        ditos = [k for k in x["args"] if k in ("valor", "descricao")]
        mensagem = self.pessoa(
            "gasto", "avisar que acabou de gastar, para anotar (uma afirmação, não uma pergunta): %s." % descricao(x, self.mes),
            lambda m: not m.endswith("?") and mensagem_serve(m, x, self.mes, ditos), chamada=x)
        self.consultar(x, x["resultado"])
        livres = [f for f in FRASES_DE_GASTO if self.aceita(f) and not self._parecida(f)]
        if not livres:
            raise _Desiste("gasto")
        resposta = self._falar(self.rnd.choice(livres), None)
        self.registrar("gasto", mensagem, {"f": x["f"], "args": x["args"]}, resposta)

    def sem_dado(self):
        vazias = [x for x in self.tabela if x["f"] != "registrar_gasto" and not self._tem_dados(x)]
        if vazias and self.rnd.random() < 0.5:
            x = self.rnd.choice(vazias)
            mensagem = self.pessoa("sem_dado", "saber " + descricao(x, self.mes) + ".",
                                   lambda m: mensagem_serve(m, x, self.mes), chamada=x)
            self.consultar(x, x["resultado"])
            resposta = self.assistente("sem_dado", "Diga com clareza o que o resultado mostra.", chamada=x,
                                       obrigatorio=x["resultado"])
            self.registrar("sem_dado", mensagem, {"f": x["f"], "args": x["args"]}, resposta)
            return
        assunto = self.rnd.choice(["quanto o investimento rendeu", "o limite do cartão", "o score de crédito",
                                   "o saldo que está na conta do banco", "quanto o dólar está hoje"])
        mensagem = self.pessoa("sem_dado", "saber %s." % assunto)
        resposta = self.assistente("sem_dado", "O app não tem essa informação: diga isso, sem inventar.", sem_dados=True,
                                   valida=lambda r: _NAO_SABE.search(r) is not None)
        self.registrar("sem_dado", mensagem, None, resposta)


def montar_conversa(cenario, tipos, professor, rnd, aceita=None, abre=None):
    """A conversa com essas trocas, ou None se alguma não saiu mesmo refeita [TENTATIVAS_POR_TROCA] vezes."""
    c = _Conversa(cenario, professor, rnd, aceita, abre)
    for tipo in tipos:
        for _ in range(TENTATIVAS_POR_TROCA):
            antes = c.guardar()
            try:
                getattr(c, tipo)()
                break
            except _Desiste:
                c.voltar(antes)
        else:
            return None
    return {"cenario": cenario["id"], "perfil": cenario["perfil"], "hoje": cenario["hoje"], "trocas": c.trocas,
            "partes": c.partes}


def sortear_tipos(rnd):
    n = rnd.choices(*TAMANHOS)[0]
    tipos = []
    while len(tipos) < n:
        tipo = rnd.choices(TIPOS, PESOS)[0]
        if tipo == "acompanhamento" and not any(t in ("consulta", "falta") for t in tipos):
            tipo = "consulta"
        tipos.append(tipo)
    return tipos


# ---------------------------------------------------------------- execução

def professor_real(pedido, seed):
    prompt = ("<|im_start|>system\n" + pedido.sistema + "<|im_end|>\n<|im_start|>user\n" + pedido.usuario
              + "<|im_end|>\n<|im_start|>assistant\n")
    temperatura, n = {"pessoa": (0.9, 60), "assistente": (0.7, 220), "juiz": (0.0, 4)}[pedido.papel]
    texto = gp.completar(prompt, seed=seed, temperatura=temperatura, n_predict=n)
    return texto.split("\n")[0] if pedido.papel == "pessoa" else texto


def _ler(caminho):
    caminho = Path(caminho)
    if not caminho.exists():
        return []
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def gerar(cenarios_path, saida, quantas, professor=professor_real, workers=4, log=print):
    cenarios = _ler(cenarios_path)
    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    prontas = _ler(saida)
    filtro, perguntas = filtros(quantas)
    for c in prontas:
        filtro.usar([t["resposta"] for t in c["trocas"]])
        perguntas.usar([t["pergunta"] for t in c["trocas"][:1]])
    total, proximo = len(prontas), max((c["id"] for c in prontas), default=-1) + 1

    def tentar(i):
        rnd = random.Random(40_000 + i)
        try:
            return i, montar_conversa(rnd.choice(cenarios), sortear_tipos(rnd), professor, rnd,
                                      aceita=lambda r: filtro.aceita([r]), abre=lambda p: perguntas.aceita([p])), None
        except RuntimeError as erro:  # uma conversa que o professor recusa não derruba a geração
            return i, None, erro

    sem_aprovar = erros = feitas = 0
    with open(saida, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        andando = set()
        while total < quantas:
            # cada vaga que abre já recebe a próxima: esperar um lote inteiro deixava a placa parada
            while len(andando) < workers:
                andando.add(pool.submit(tentar, proximo))
                proximo += 1
            terminadas, andando = wait(andando, return_when=FIRST_COMPLETED)
            for futuro in terminadas:
                i, conversa, erro = futuro.result()
                feitas += 1
                erros = erros + 1 if erro else 0
                if erros >= workers * 4:  # professor fora do ar
                    raise erro
                sem_aprovar += 1
                if total < quantas and conversa is not None:
                    respostas = [t["resposta"] for t in conversa["trocas"]]
                    abertura = [t["pergunta"] for t in conversa["trocas"][:1]]
                    if filtro.aceita(respostas) and perguntas.aceita(abertura):
                        filtro.usar(respostas)
                        perguntas.usar(abertura)
                        f.write(json.dumps({"id": i, **conversa}, ensure_ascii=False) + "\n")
                        f.flush()
                        total += 1
                        sem_aprovar = 0
                if feitas % (workers * 4) == 0:
                    log("[conversas] tentativas %d  prontas %d" % (feitas, total))
            if sem_aprovar >= SEM_APROVAR_ANTES_DE_PARAR:
                raise RuntimeError("nenhuma conversa aprovada em %d tentativas seguidas" % sem_aprovar)
    log("[conversas] tentativas %d  prontas %d" % (feitas, total))
    return total


def amostra(saida):
    """As conversas em texto, para a pessoa dona do app ler antes da geração completa."""
    blocos = ["# Amostra de conversas geradas (dados inventados)\n"]
    for n, c in enumerate(_ler(saida), 1):
        resumo = c["partes"][0][0].split("RESUMO (valores em reais)", 1)[1].split("<|im_end|>")[0].strip()
        blocos.append("## Conversa %d (%s)\n" % (n, c["perfil"]))
        blocos.append("<details><summary>Dados da pessoa</summary>\n\n```\n%s\n```\n</details>\n" % resumo)
        for t in c["trocas"]:
            linhas = ["**Pessoa:** " + t["pergunta"]]
            if t["tipo"] == "falta" and t["chamada"]:
                linhas.append("_(o app pede o que falta, antes de consultar: %s)_" % t["chamada"]["f"])
            elif t["chamada"]:
                args = ", ".join("%s=%s" % kv for kv in t["chamada"]["args"].items())
                linhas.append("_(o app consulta: %s%s)_" % (t["chamada"]["f"], " — " + args if args else ""))
            if t.get("dados"):
                linhas.append("\n".join("> " + x for x in t["dados"].split("\n")))
            linhas.append("**IA:** " + t["resposta"])
            blocos.append("\n\n".join(linhas) + "\n")
    return "\n".join(blocos)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantas", type=int, default=50)
    ap.add_argument("--cenarios", default=str(CENARIOS))
    ap.add_argument("--saida", default=str(GERADOS / "conversas5.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amostra", help="só imprime em texto as conversas deste arquivo")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.amostra:
        print(amostra(a.amostra))
        return
    gerar(a.cenarios, a.saida, a.quantas, workers=a.workers, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
