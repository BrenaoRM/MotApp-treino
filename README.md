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

## O que ainda não veio para cá

- Os scripts do contrato 5 (`contrato5.py`, `gerar_conversas.py` e testes) seguem na branch `ia-natural` do app, em uso. Trazer quando ela terminar.
- Modelos, dados gerados, binários e venvs continuam em `StudioProjects/MotApp-ia/ia/` (fora do git). Estão em uso; mover depois para `StudioProjects/MotApp-modelos`.
- O treino do classificador de extrato é do projeto do Gustavo (`transactionalclassifier_generator`) e não está aqui.
