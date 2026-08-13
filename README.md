# Projeto de Parceria — Duelo de Modelos: XGBoost x SVM (Titanic)

Projeto final do módulo "Duelo de Modelos 4", curso Profissão: Cientista de Dados (EBAC), em parceria com a Semantix. Objetivo: prever a sobrevivência de passageiros do Titanic (dataset clássico da competição Kaggle), superando a referência da aula (4 features, sem validação cruzada real) por meio de feature engineering, validação cruzada estratificada e busca de hiperparâmetros.

## 1. Coleta de dados

- **Fonte:** dataset público do Titanic, disponibilizado nos arquivos `train.csv` (891 registros, 12 colunas, com o rótulo `Survived`) e `test.csv` (418 registros, 11 colunas, sem rótulo — usado para submissão).
- **Qualidade dos dados na origem:** valores faltantes relevantes em `Age` (~20%), `Cabin` (~77%) e `Embarked` (2 registros).
- **Tratamento aplicado:**
  - Extração de `Title` (Mr/Mrs/Miss/Master/Rare) a partir do campo `Name`, via regex — proxy melhor de idade/status social do que `Sex` + `Pclass` isolados, e menos sensível aos faltantes de `Age`.
  - Criação de `FamilySize` (`SibSp + Parch + 1`) e `IsAlone`.
  - Extração de `Deck` a partir da primeira letra de `Cabin` (faltantes tratados como categoria própria `M`).
  - Transformação `Fare_log` (log de `Fare`) para reduzir assimetria da distribuição.
  - Imputação de `Age` e `Fare` faltantes com a mediana calculada **apenas no treino**, aplicada depois ao teste — evita vazamento de dados (data leakage).
  - Codificação: `Sex` binário; `Title`, `Deck`, `Embarked` via one-hot encoding (`pd.get_dummies`), com realinhamento de colunas entre treino e teste (`reindex`) para tratar categorias que só aparecem em um dos conjuntos (ex.: `Deck_T`).

## 2. Modelagem

- **Candidatos avaliados:** XGBoost, SVM (kernel RBF) e Random Forest, como baseline com as mesmas features de engenharia.
- **Estratégia de validação:** `StratifiedKFold` (5 folds), mesma partição para todos os modelos — comparação justa. Holdout interno adicional de 20% (nunca visto pelo modelo final) para leitura honesta de erro tipo I/II, evitando o problema identificado no notebook de referência da aula (avaliação sobre os próprios dados de treino, que mede memorização e não generalização).
- **Ajuste de hiperparâmetros:** `GridSearchCV` para XGBoost (max_depth, n_estimators, learning_rate, subsample, colsample_bytree) e SVM (C, kernel, gamma, class_weight).

| Etapa | Modelo | Acurácia (CV, 5-fold) |
|---|---|---|
| Referência da aula (features mínimas) | XGBoost | 0,811 |
| Baseline com feature engineering | XGBoost | 0,817 |
| Baseline com feature engineering | SVM rbf | 0,817 |
| Baseline com feature engineering | Random Forest | 0,809 |
| **Tunado (GridSearchCV)** | **XGBoost** | **0,846** |
| Tunado (GridSearchCV) | SVM rbf | 0,823 |

- **Modelo vencedor:** XGBoost tunado (`max_depth=5, n_estimators=100, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0`), treinado com toda a base de treino para a submissão final.
- **Avaliação em holdout interno:** acurácia 0,81; recall da classe positiva (sobreviventes) de 0,70 — ponto de atenção discutido nas conclusões.

## 3. Conclusões

- O feature engineering isolado trouxe ganho marginal (0,811 → 0,817); o salto relevante de desempenho veio do tuning de hiperparâmetros via `GridSearchCV` (0,817 → 0,846).
- **XGBoost superou o SVM** tanto no baseline quanto após o tuning. Isso é coerente com a natureza da base: muitas variáveis categóricas com interações não lineares (ex.: `Title=Master` combinado com `Pclass=3`), que árvores de decisão capturam diretamente, enquanto o SVM depende do kernel escolhido "adivinhar" essa forma de fronteira — mesmo padrão já observado nos módulos anteriores (XGBoost x SVM na base de propensão de compra).
- A matriz de confusão do holdout (97 VN / 13 FP / 21 FN / 48 VP) mostra que o modelo erra mais por falso negativo do que por falso positivo — reflexo do desbalanceamento moderado da base (~38% de sobreviventes). Em um cenário com custo assimétrico entre os dois tipos de erro, valeria testar `scale_pos_weight` no XGBoost ou otimizar por F1/recall da classe positiva em vez de acurácia pura.
- A importância de variáveis do modelo final confirma o padrão histórico do dataset ("mulheres e crianças primeiro"): `Title_Mr` e `Sex` dominam, com `Title` superando `Age` bruta — evidência de que a engenharia de variáveis extraiu sinal que estava escondido nos valores faltantes de idade.
- **Limitação:** análise restrita às variáveis originais do dataset, sem dados externos. Ganhos adicionais provavelmente exigiriam engenharia de variáveis mais sofisticada (ex.: agrupamento por sobrenome/família) ou ensembles combinando XGBoost e SVM.

## Estrutura do repositório

```
├── MOD41_EXERCICIO_DUELOFINAL_resolvido.ipynb   # notebook completo (coleta, modelagem, visualização)
├── submission.csv                                # predições finais para o Kaggle
└── README.md                                     # esta documentação
```
