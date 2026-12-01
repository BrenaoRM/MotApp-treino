# MotApp-treino (privado)

Material de treino, avaliação e planos do [MotApp](https://github.com/BrenaoRM/MotApp). Saiu do repositório público em 2026-12-01, com o histórico dos commits.

| Pasta | Conteúdo |
|---|---|
| `ia/llm/` | Treino, avaliação e publicação do modelo da IA avançada (LLM local). Ver `ia/llm/README.md` |
| `ia/` (raiz) e `ia/finai/` | Trabalho de SIN 323: o porte do FinIA (embeddings MiniLM, Isolation Forest, intenções). Histórico: o app não usa mais |
| `ia/resultados/` | Tabelas e métricas |
| `ia/comparacao/` | Medições que decidiram a troca do MiniLM pelo classificador de extrato e as regras de alerta |
| `docs/` | Designs e planos |

## Onde os scripts acham o app

`ia/caminhos.py` usa a pasta `MotApp` ao lado desta. Para outra cópia: `MOTAPP_DIR=C:/caminho/do/app`.

- A versão do llama.cpp agora fica no app, em `app/src/main/cpp/VERSAO_LLAMA_CPP` (a compilação do app a lê).
- Os scripts do FinIA precisam de uma cópia do app que ainda tenha o MiniLM: `git -C ../MotApp worktree add ../MotApp-finia v1.29` e `MOTAPP_DIR=../MotApp-finia`. O `avaliar_atipicos.py` chama um teste Kotlin que existe só nessa versão.

## Publicar o catálogo de modelos

`publicar_catalogo.py` tira o número de sequência do arquivo local `ia/llm/catalogo/catalogo-c<N>.json` (fora do git), e o app ignora um catálogo com sequência menor que a já vista. Em 2026-12-01 foram copiados para cá o `c2` (sequência 2) e o `c4` (sequência 4), iguais aos publicados. Publicar sempre desta pasta; antes, conferir a sequência publicada:

```
gh release download modelo-ia-catalogo --repo BrenaoRM/MotApp -p catalogo-c4.json -O -
```

Os GGUF não estão aqui: passar `--gguf` com a pasta deles. Se alguém publicar de uma pasta antiga (`MotApp-publicar`, `MotApp-ia`), copiar o catálogo novo para cá. A chave privada continua em `%USERPROFILE%\.motapp\catalogo.pem`.

## Contrato 5 (conversa natural)

`contrato5.py`, `gerar_conversas.py` e os testes vieram do commit 1.0.278 da branch `ia-natural` (2026-12-01). Enquanto o contrato 5 não entrar na `master`, rodar com `MOTAPP_DIR=C:/Users/Breno/StudioProjects/MotApp-natural`, que tem o `contrato5.json` e os goldens.

- Dados gerados em `ia/llm/dados/gerados` (fora do git; cópia de 2026-12-01, a original ficou na `MotApp-natural`).
- O professor é um `llama-server` na porta 8081; binário, modelo e venv ficam em `StudioProjects/MotApp-ia/ia/`.
- Cenários: o teste `CenariosDeConversa` do app com `-Dexportar.cenarios=<caminho absoluto em ia/llm/dados/gerados>`.

## O que ainda não veio para cá

- Modelos, binários e venvs continuam em `StudioProjects/MotApp-ia/ia/` (fora do git). Estão em uso; mover depois para `StudioProjects/MotApp-modelos`.
- O treino do classificador de extrato é do projeto do Gustavo (`transactionalclassifier_generator`) e não está aqui.
