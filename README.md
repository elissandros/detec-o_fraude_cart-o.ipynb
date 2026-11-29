# Detecção de Fraude em Cartão de Crédito

Projeto de classificação binária que identifica transações fraudulentas em uma base
real de cartões de crédito, comparando três algoritmos e explicando as decisões do
modelo com SHAP.

---

## 1. O problema

Bancos e emissores de cartão precisam decidir, em milissegundos, se uma transação
é legítima ou fraude. Errar para um lado significa prejuízo direto; errar para o
outro significa bloquear o cartão de um cliente honesto.

A base usada é a [Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv),
com 284.807 transações e 31 colunas:

- `Time`: segundos desde a primeira transação do registro
- `Amount`: valor da transação
- `Class`: variável resposta, 1 para fraude e 0 para normal
- `V1` a `V28`: componentes obtidos por PCA, já anonimizados para proteger a privacidade

São 284.315 transações normais e 492 fraudes.

### Por que o desbalanceamento muda a forma de avaliar

Apenas 0,1727% das transações são fraude. Isso cria uma armadilha: um modelo que
responde "não é fraude" para tudo acerta 99,83% das vezes e não serve para nada.

Por isso a acurácia foi descartada como métrica principal. O foco passou para as
métricas da classe fraude:

- **Recall**: das fraudes reais, quantas o modelo encontrou
- **Precisão**: das transações marcadas como fraude, quantas eram fraude de verdade
- **F1**: a média harmônica entre as duas

A escolha entre recall e precisão é econômica, não estatística. Deixar passar uma
fraude custa o valor da transação e o chargeback. Bloquear um cliente honesto custa
atrito, ligação para o call center e, às vezes, o cliente. Este projeto prioriza
recall, mas mede o preço dessa escolha em falsos positivos.

---

## 2. Preparação dos dados

**Log do valor.** `Amount` varia de 0 a 25.691, uma amplitude que distorce modelos
sensíveis a escala. Aplicando `np.log1p` a distribuição fica mais próxima de uma
normal e os valores extremos perdem poder de desestabilizar o treino. A coluna
original foi removida e substituída por `Amount_log`.

**Padronização.** `StandardScaler` foi ajustado apenas no conjunto de treino
(`fit_transform`) e somente aplicado no teste (`transform`). Isso evita vazamento
de dados: o modelo não pode conhecer a média e o desvio do conjunto que vai avaliá-lo.

**Divisão treino/teste.** `train_test_split` com 30% para teste, `stratify=y` e
`random_state=42`. O `stratify` é essencial aqui: sem ele, um sorteio casual poderia
deixar pouquíssimas fraudes no teste e todas as métricas ficariam instáveis. O
resultado preservou a proporção, com 148 fraudes no conjunto de teste.

**Desbalanceamento no treino.** Nos modelos scikit-learn foi usado
`class_weight='balanced'`, que faz o erro em fraude pesar aproximadamente 578 vezes
mais que o erro em transação normal. No XGBoost o mesmo efeito foi obtido com
`scale_pos_weight`.

A matriz de entrada ficou com 30 colunas: `Time`, as 28 componentes `V` e `Amount_log`.

---

## 3. Comparação entre os modelos

Métricas da classe fraude (148 casos no conjunto de teste):

| Modelo | Precisão | Recall | F1 | Acurácia |
|---|---|---|---|---|
| Regressão Logística (baseline) | 0,065 | **0,872** | 0,121 | 0,978 |
| Random Forest | **0,972** | 0,710 | **0,820** | 0,9995 |
| XGBoost | 0,698 | 0,811 | 0,750 | 0,999 |

**Regressão Logística.** O baseline encontrou 129 das 148 fraudes, mas ao custo de
1.862 alarmes falsos. É o modelo mais transparente e serve como régua, não como
solução: uma precisão de 6,5% inviabiliza a operação.

**Random Forest.** O melhor F1 dos três. A matriz de confusão mostra o trade-off
com clareza:

