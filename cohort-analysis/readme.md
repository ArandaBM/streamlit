# 📊 Análise de Retenção com Cohort

Este projeto apresenta uma ferramenta interativa desenvolvida com Python e Streamlit para realizar a Análise Cohort, permitindo a visualização clara e detalhada da retenção de usuários ao longo do tempo.

![Prévia da aplicação](img/exemplo.png)

## 💡 O que é a Análise Cohort?
A Análise Cohort agrupa usuários que compartilham uma característica comum (por exemplo, data de cadastro ou campanha de marketing) para acompanhar seu comportamento ao longo do tempo, permitindo identificar padrões de retenção e engajamento.

## 🚀 Funcionalidades
- **Upload de Dados**: Carregue facilmente arquivos CSV personalizados ou utilize dados sintéticos disponibilizados como exemplo.
- **Segmentação Inteligente**: Opções automáticas para seleção de colunas de identificação de usuários, datas e segmentações por categoria.
- **Visualização Interativa**: Heatmaps interativos usando Plotly para explorar retenção em valores absolutos ou percentuais.
- **Personalização**: Escolha entre diversas paletas de cores e parâmetros configuráveis diretamente na interface intuitiva.
- **Informações Rápidas**: Métricas essenciais como total de usuários, período analisado e retenção média imediatamente disponíveis.

## 🛠️ Tecnologias Utilizadas
- **Python**: pandas
- **Streamlit**: Interface gráfica interativa
- **Plotly**: Visualização dinâmica e interativa de dados

## 🧑‍💻 Como utilizar?

Na raiz do repositório, com Python 3.11 ou superior:

```bash
python -m pip install -r cohort-analysis/requirements.txt
python -m streamlit run cohort-analysis/app.py
```

O app começa com os dados de exemplo incluídos no repositório. Para usar seus dados, carregue um CSV UTF-8 com cabeçalho, separado por vírgulas, com uma coluna de ID e uma coluna de data do evento. Prefira datas no formato `AAAA-MM-DD` para evitar ambiguidade. Datas com fuso horário são convertidas para UTC.

O mês 0 é o mês do primeiro evento de cada usuário dentro do intervalo selecionado. Ao segmentar, o primeiro evento é calculado por usuário e segmento. A retenção de cada mês é a proporção dos usuários da coorte que tiveram pelo menos um evento naquele mês. Meses observados sem eventos aparecem como zero. Meses posteriores ao fim do intervalo ficam em branco. A retenção média considera as células observadas a partir do mês 1, incluindo os zeros.

## 📌 Aplicações
- Avaliação de campanhas de marketing
- Análise da retenção de usuários
- Otimização da experiência do usuário (UX)
- Redução do churn

## 🤝 Contribuições
Contribuições são sempre bem-vindas! Fique à vontade para abrir issues, sugerir melhorias ou enviar pull requests.

## 🔗 Conecte-se comigo
- [Meu LinkedIn](https://linkedin.com/comm/mynetwork/discovery-see-all?usecase=PEOPLE_FOLLOWS&followMember=brunoarandati)

---

Desenvolvido com ❤️ por Bruno Moraes Aranda.