# 🎮 Predição de Sucesso Comercial e de Crítica de Jogos RPG na Plataforma Steam

Este projeto tem como objetivo implementar um pipeline ponta a ponta de Machine Learning para estimar a probabilidade de um jogo do gênero **RPG (*Role-Playing Game*)** atingir sucesso comercial e de crítica na plataforma Steam.


## 1. Visão Geral e Formulação Matemática

Como a Valve/Steam não divulga números públicos de unidades vendidas, o mercado utiliza o volume de avaliações (*reviews*, restritas a compradores do jogo) como *proxy* direto de tração comercial (Método Boxleiter).

Para eliminar o viés de tempo de exposição na loja entre jogos antigos e recentes, a variável alvo binária $Y \in \{0, 1\}$ é calculada apenas para títulos com janela mínima de maturação de 30 dias ($\Delta t_{\text{meses}} \ge 1$) a partir de duas métricas:

1. Velocidade Mensal de Avaliações ($V_R$, Critério Comercial):
   $$V_R = \frac{R_{\text{pos}} + R_{\text{neg}}}{\max(\Delta t_{\text{meses}}, 1)}$$
2. Taxa de Aprovação da Comunidade ($Q$,Critério de Crítica):
   $$Q = \frac{R_{\text{pos}}}{R_{\text{pos}} + R_{\text{neg}}}$$
3. Regra de Decisão Conjunta (`AND` Lógico):
   $$Y = \begin{cases} 1 \text{ (Sucesso)}, & \text{se } V_R \ge 50 \text{ avaliações/mês e } Q \ge 0.80 \text{ (80\% de aprovação)} \\ 0 \text{ (Fracasso)}, & \text{caso contrário} \end{cases}$$

### Prevenção de *Data Leakage* (Vazamento de Dados)

Todas as variáveis acumuladas *após* o lançamento (`positive_reviews`, `negative_reviews`, `total_reviews`, `owners`, `average_playtime` e `ccu`) são utilizadas unicamente para calcular o rótulo $Y$ e integralmente descartadas antes da montagem da matriz preditiva $X$.

A matriz $X$ final possui **29 features exclusivamente pré-lançamento**:
- **4 Variáveis Numéricas**: `price_usd`, `min_ram_gb`, `num_languages_text`, `num_languages_audio`;
- **3 Variáveis Binárias de Produto**: `has_controller_support`, `has_achievements`, `is_self_published`;
- **22 Variáveis Binárias de Subgênero (*Multi-Hot Encoding*)**: `tag_action_rpg`, `tag_turn_based`, `tag_crpg`, `tag_jrpg`, `tag_souls_like`, `tag_open_world`, `tag_story_rich`, etc.

---

## 2. Estrutura do Repositório

```text
steam-rpg-mlops/
├── data/
│   └── steam_rpg_dataset.csv         # Dataset coletado via APIs (SteamSpy + Steam Store)
├── models/
│   └── model.pkl                     # Artefato serializado do Modelo Campeão (Random Forest)
├── notebooks/
│   └── 01_eda_laboratorio.ipynb      # Laboratório: EDA, fronteira de decisão, importância de features e testes
├── src/
│   ├── __init__.py
│   ├── steam_api_collector.py        # Extrator em 2 etapas (SteamSpy API + Steam Store API)
│   ├── preprocess.py                 # Filtro de maturação (>= 30 dias), cálculo de Y e trava anti-leakage
│   └── train.py                      # Treinamento balanceado, tracking no MLflow (SQLite) e exportação do modelo
├── api/
│   └── main.py                       # Serviço REST FastAPI (endpoints /health e POST /predict)
├── app/
│   └── streamlit_app.py              # Dashboard interativa para simulação de novos RPGs pré-lançamento
├── tests/
│   └── test_pipeline.py              # Testes automatizados (Pytest) validando ausência de leakage e inferência
├── MATEMATICA_DO_SUCESSO.md          # Documentação detalhada da formulação matemática do alvo Y
├── INTRODUCAO_E_METODOLOGIA.md       # Fundamentação teórica e metodológica do trabalho
├── requirements.txt                  # Dependências do projeto
└── README.md                         # Guia de instalação e execução
```

---

## 3. Guia Passo a Passo de Execução do Projeto

### Passo 1: Preparar o Ambiente Virtual e Instalar Dependências

No terminal, dentro da pasta raiz do projeto, crie/ative o ambiente virtual Python e instale os pacotes:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install "sqlalchemy==2.0.36"
```

---

### Passo 2: Executar a Dashboard Interativa no Streamlit *(Simulador Visual)*

A dashboard carrega automaticamente o modelo campeão salvo em `models/model.pkl` e permite simular o lançamento de novos jogos RPG ajustando preço, memória RAM, quantidade de idiomas, suporte a controles e *tags* de subgênero.

Com o ambiente virtual (`venv`) ativo, execute no terminal:

```bash
streamlit run app/streamlit_app.py --server.port 8501 --theme.base "light" --theme.primaryColor "#0066cc"
```

- O painel abrirá automaticamente no navegador em: **http://localhost:8501**

---

### Passo 3: Abrir e Verificar o Jupyter Notebook (`notebooks/01_eda_laboratorio.ipynb`)

O notebook contém toda a Análise Exploratória de Dados (EDA), o gráfico da fronteira matemática de decisão ($V_R$ vs. $Q$), a comparação entre os classificadores e a análise de importância das variáveis pré-lançamento (impacto das faixas de preço, requisitos de RAM e localização).

Para abrir o notebook:
1. **Pelo VS Code**: Basta clicar no arquivo `notebooks/01_eda_laboratorio.ipynb`, selecionar o kernel da `venv` no canto superior direito e clicar em **Run All**.
2. **Ou pelo navegador via Jupyter**:
   ```bash
   jupyter notebook notebooks/01_eda_laboratorio.ipynb
   ```

---

### Passo 4: Executar o Pré-processamento e o Treinamento com MLflow

1. **Verificar o resumo do pré-processamento e a trava anti-*Data Leakage***:
   ```bash
   python3 src/preprocess.py
   ```
   *(Exibe o total de 295 jogos maduros com $\ge 30$ dias de loja, proporção de 74,9% de sucessos vs. 25,1% de fracassos, 29 features pré-lançamento e divisão estratificada 80% treino / 20% teste).*

2. **Treinar os modelos candidatos e registrar no banco local do MLflow (`sqlite:///mlflow.db`)**:
   ```bash
   # 1. Baseline Linear (Logistic Regression)
   python3 src/train.py --model-type lr

   # 2. Gradient Boosting (Balanced)
   python3 src/train.py --model-type gb --n-estimators 150 --max-depth 3

   # 3. Modelo Campeão: Random Forest (Balanced) -> Salvo em models/model.pkl
   python3 src/train.py --model-type rf --n-estimators 200 --max-depth 8
   ```

3. **Visualizar o Painel Comparativo do MLflow no navegador**:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
   - Acesse http://127.0.0.1:5000 e selecione o experimento **`steam_rpg_success_prediction`** para comparar os gráficos e métricas das execuções.

---

### Passo 5: Executar os Testes Automatizados (Pytest) e a API FastAPI (Opcional)

1. **Rodar a suíte de testes automatizados (`tests/test_pipeline.py`)**:
   ```bash
   pytest -v
   ```
   *(Valida a remoção obrigatória das 6 colunas pós-lançamento, a regra matemática de maturação $\ge 30$ dias e o contrato de resposta `HTTP 200` com probabilidade em $[0, 1]$ da API).*

2. **Subir o servidor REST FastAPI isoladamente**:
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```
   - Documentação interativa (Swagger UI): http://127.0.0.1:8000/docs

---

### Passo 6: Coleta de Dados via API da Steam *(Dataset já incluso, passo meramente ilustrativo)*

O dataset coletado já está versionado em `data/steam_rpg_dataset.csv` (299 títulos). Caso deseje executar uma nova coleta diretamente das APIs SteamSpy + Steam Store (respeitando o *rate limit* de 1,5s por chamada da Valve):

```bash
python3 src/steam_api_collector.py --output data/steam_rpg_dataset.csv --max-games 300
```

---

## 4. Resumo dos Resultados (Conjunto de Teste — Pesos Balanceados)

Devido ao desbalanceamento natural das classes (74,9% vs. 25,1%), o uso isolado da Acurácia foi descartado em favor de **4 métricas oficiais**, tendo o **F1-Score** (média harmônica entre *Precision* e *Recall*) como métrica primária definitiva:

| Modelo Avaliado (`class_weight="balanced"`) | F1-Score *(Primária)* | PR-AUC | Recall | Precision | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **Random Forest (`rf`)** | **0.9032 (90,32%)** | **0.8756** | **0.9545** | 0.8571 | **Modelo Campeão (`model.pkl`)** |
| 🥈 **Gradient Boosting (`gb`)** | 0.8148 (81,48%) | 0.8700 | 0.7500 | **0.8919** | Candidato |
| 🥉 **Logistic Regression (`lr`)** | 0.7805 (78,05%) | 0.8870 | 0.7273 | 0.8421 | Baseline Linear |
