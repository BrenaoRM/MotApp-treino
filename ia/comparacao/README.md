# Medições de 2026-12-01

Todas precisam de uma cópia do app com os dois modelos (commit `1.0.270`, em `organizacao`/`master`) em `MOTAPP_DIR`.
Rodar com o venv do FinIA. Dados sintéticos do gerador do FinIA, salvo o teste de texto curto (41 frases escritas à mão).

| Script | Argumentos | Mede |
|---|---|---|
| `texto_curto.py` | pasta do app | MiniLM x classificador de extrato sem histórico |
| `com_historico.py` | pasta do app, pasta do cache de vetores | idem com 0 a 100 lançamentos; ajusta a memória por palavra |
| `variantes_palavras.py` | idem | variantes da regra de palavras |
| `alertas.py` | nenhum | regras simples de gasto fora do padrão |

## Números

Texto curto, sem histórico (acertos / erros / sem sugestão, de 41): MiniLM 23 / 6 / 12; extrato (modelo de 2026-12-01) 35 / 1 / 5.

Com histórico, 15 usuários de teste (acerto / erro, em fração dos gastos):

| Lançamentos | MiniLM | Memória + extrato |
|---|---|---|
| 0 | 0,456 / 0,167 | 0,136 / 0,095 |
| 5 | 0,354 / 0,096 | 0,238 / 0,146 |
| 10 | 0,370 / 0,070 | 0,304 / 0,176 |
| 20 | 0,470 / 0,073 | 0,454 / 0,146 |
| 50 | 0,569 / 0,040 | 0,697 / 0,079 |
| 100 | 0,642 / 0,027 | 0,814 / 0,051 |

As categorias desses usuários são renomeadas ou agrupadas e não batem com as padrão do app, o que prejudica o classificador de extrato com pouco histórico.

Alertas (regra escolhida: valor >= R$ 30, repetida em até 3 dias com no máximo 3 ocorrências, ou >= 3x a mediana do
lugar com 3 visitas anteriores): chave = estabelecimento, precisão 0,66 e revocação 0,38 (repetidas 80 certas, 0 falsas).
Antes (Isolation Forest, chave do app): precisão 0,51 e revocação 0,44. Com a descrição bruta do extrato como chave,
só as repetidas aparecem (80 certas, 0 falsas), porque o texto muda a cada compra.
