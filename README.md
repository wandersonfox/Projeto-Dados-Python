# Projeto-Dados-Python
Projetos e exercicios de Python e Analise de dados
# Detecção de Fraudes em Transações Financeiras

## 1. Sobre o projeto

Este projeto tem como objetivo identificar transações financeiras fraudulentas utilizando técnicas de Machine Learning e classificação supervisionada.

O principal desafio é o desbalanceamento das classes: a quantidade de transações legítimas é muito maior do que a quantidade de transações fraudulentas.

Na base utilizada, aproximadamente 99,83% das transações são legítimas e apenas 0,17% são fraudes.

Esse desbalanceamento influencia diretamente a avaliação dos modelos. Um algoritmo pode apresentar uma acurácia muito alta simplesmente por classificar quase todas as transações como legítimas, mas ainda deixar passar diversas fraudes.

Por esse motivo, a avaliação não deve considerar somente a acurácia. Foram utilizadas três métricas principais:

- *Precision (Precisão):* indica quantas transações identificadas como fraude realmente eram fraudulentas.
- *Recall (Revocação):* indica quantas das fraudes existentes foram identificadas pelo modelo.
- *F1-score:* representa o equilíbrio entre precisão e recall.

Nesse problema, o recall é especialmente importante, pois queremos reduzir a quantidade de fraudes que passam despercebidas.

## 2. Preparação dos dados

Foi utilizada a base de dados Credit Card Fraud Detection, disponibilizada pelo TensorFlow.

A variável Class representa a classificação da transação:
- 0: transação legítima.
- 1: transação fraudulenta.

As etapas de preparação foram:

1. Importação dos dados utilizando Pandas.
2. Análise da distribuição das classes para identificar o desbalanceamento.
3. Feature Engineering: criação da variável Amount_log, aplicando a transformação logarítmica log1p sobre o valor das transações.
4. Padronização da variável Amount utilizando StandardScaler, criando a variável Amount_scaled.
5. Separação das variáveis independentes (X) e da variável-alvo (y).
6. Divisão dos dados em treinamento e teste, utilizando 70% para treinamento e 30% para teste.
7. Utilização de stratify=y para preservar a proporção das classes nas duas amostras.

Também foram exploradas duas técnicas de balanceamento:

- *Undersampling:* redução da quantidade de transações legítimas.
- *SMOTE:* criação de exemplos sintéticos da classe minoritária.

Além disso, foi utilizado class_weight='balanced' no modelo Random Forest para considerar o desbalanceamento durante o treinamento.

## 3. Comparação entre os modelos

Foram avaliados três algoritmos de classificação:

- Regressão Logística (Logistic Regression).
- Random Forest.
- XGBoost.

Os resultados abaixo representam o desempenho na classe positiva (fraude).

| Modelo | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística (0,5) | 0,87 | 0,66 | 0,75 |
| Random Forest | 0,84 | 0,76 | 0,79 |
| XGBoost | 0,06 | 0,04 | 0,05 |

### Análise dos resultados

*Regressão Logística:* apresentou precisão de 0,87 e recall de 0,66. Isso significa que o modelo conseguiu identificar aproximadamente 66% das fraudes, mantendo uma boa precisão.

*Random Forest:* apresentou o melhor resultado geral, com recall de 0,76 e F1-score de 0,79. Apesar de apresentar uma precisão um pouco menor que a Regressão Logística, conseguiu identificar mais fraudes.

*XGBoost:* apresentou resultados inferiores na configuração testada, com F1-score de 0,05. Isso demonstra que um algoritmo mais complexo não necessariamente apresenta melhor desempenho.

Com base nas métricas, o Random Forest apresentou o melhor equilíbrio entre precisão e recall entre os modelos avaliados.

## 4. Limiar de decisão e explicabilidade com SHAP

### Ajuste do limiar de decisão

Na Regressão Logística, foi testado o limiar de decisão padrão de 0,5 e, posteriormente, um limiar de 0,3.

O objetivo foi observar como a alteração do limite de classificação influencia a identificação das fraudes.

| Limiar | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| 0,5 | 0,87 | 0,66 | 0,75 |
| 0,3 | 0,85 | 0,71 | 0,77 |

Com o limiar de 0,3, o recall aumentou de 0,66 para 0,71, enquanto a precisão apresentou uma pequena redução.

Isso acontece porque um limiar menor permite classificar mais transações como suspeitas, aumentando a possibilidade de identificar fraudes, mas também podendo gerar mais falsos positivos.

O limiar de 0,3 foi utilizado para demonstrar esse equilíbrio entre precisão e recall.

### Explicabilidade com SHAP

Foi utilizada a biblioteca SHAP para analisar a importância das variáveis nas previsões do modelo XGBoost.

O gráfico de resumo apresentou as seguintes variáveis com maior importância média:

1. V16
2. V3
3. V22
4. V10
5. V14
6. V12
7. V17
8. V7
9. V1

A variável *V16* apresentou uma importância significativamente maior que as demais, seguida por V3 e V22.

Essa análise permite compreender quais características mais influenciam as previsões do modelo, contribuindo para a interpretação dos resultados.

## 5. O que foi modificado em relação à solução da Expert?

O desenvolvimento foi realizado acompanhando a solução apresentada pela Expert, reproduzindo as etapas e abordagens utilizadas no projeto.

Não foram realizadas modificações próprias em relação à implementação original.

O objetivo foi acompanhar o processo na prática, compreender as técnicas utilizadas e observar os resultados obtidos durante as etapas de preparação dos dados, treinamento, avaliação dos modelos, ajuste do limiar e explicabilidade com SHAP.

## 6. Conclusão

O projeto permitiu explorar a aplicação de Machine Learning na detecção de fraudes financeiras, demonstrando os desafios relacionados ao desbalanceamento de classes.

A comparação entre os modelos mostrou que o Random Forest apresentou o melhor equilíbrio entre precisão e recall, enquanto o ajuste do limiar na Regressão Logística demonstrou como diferentes configurações podem influenciar os resultados.

A utilização do SHAP também contribuiu para compreender quais variáveis tiveram maior influência nas previsões do modelo.

O desenvolvimento proporcionou uma experiência prática com preparação de dados, Feature Engineering, classificação supervisionada, avaliação de modelos e explicabilidade em Machine Learning.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Matplotlib
- SHAP
- Google Colab
