from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import named_colorscales
from plotly.subplots import make_subplots

APP_DIR = Path(__file__).resolve().parent
LINKEDIN_URL = "https://linkedin.com/comm/mynetwork/discovery-see-all?usecase=PEOPLE_FOLLOWS&followMember=brunoarandati"


def load_data(uploaded_file):
    if uploaded_file is None:
        return pd.read_csv(APP_DIR / "datasets" / "synthetic_data.csv")

    data = pd.read_csv(
        uploaded_file, dtype="string", keep_default_na=False, na_values=[""]
    )
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError("O número de campos nas linhas deve corresponder ao cabeçalho.")
    return data.replace(r"^\s*$", pd.NA, regex=True)


def parse_dates(series):
    values = series.astype("string").str.strip()
    # Ignore numeric identifiers and measurements when looking for date columns.
    values = values.where(values.str.contains(r"\d[ ./-]", regex=True))
    return pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dt.tz_localize(None)


def find_default_id_column(columns, date_columns):
    preferred_names = ("id", "user", "user_id", "customer_id", "client_id", "usuario", "cliente")
    for col in columns:
        if col.lower() in preferred_names:
            return col
    return next((col for col in columns if col not in date_columns), columns[0])


def preprocess_data(df, user_id_column, date_column, end_date, segment_column=None):
    events = pd.DataFrame(
        {"user_id": df[user_id_column], "activity_month": df[date_column].dt.to_period("M")}
    )
    user_group = ["user_id"]
    cohort_group = ["cohort_month"]
    if segment_column is not None:
        # The empty string is reserved for missing categories by load_data.
        events["segment"] = df[segment_column].fillna("")
        user_group.append("segment")
        cohort_group.append("segment")

    events["cohort_month"] = events.groupby(user_group)["activity_month"].transform("min")
    activity = events["activity_month"].astype("int64")
    acquisition = events["cohort_month"].astype("int64")
    events["cohort_index"] = activity - acquisition

    counts = events.groupby(cohort_group + ["cohort_index"])["user_id"].nunique().unstack()
    cohort_months = (
        counts.index.get_level_values("cohort_month") if segment_column is not None else counts.index
    )
    last_month = pd.Period(end_date, freq="M").ordinal
    months_observed = last_month - cohort_months.asi8
    offsets = pd.RangeIndex(int(months_observed.max()) + 1, name="cohort_index")
    observed = months_observed[:, None] >= offsets.to_numpy()
    counts = counts.reindex(columns=offsets).fillna(0).where(observed)
    retention = counts.div(counts[0], axis=0) * 100
    return retention, counts


def plot_interactive_cohort(retention, counts, display_type, color_palette):
    percentage = display_type == "Percentual"
    table = retention if percentage else counts
    value_format = "%{z:.0f}%" if percentage else "%{z:.0f}"
    if isinstance(table.index, pd.MultiIndex):
        segments = [
            (f"Segmento · {segment}" if segment else "Segmento · (em branco)", values.droplevel("segment"))
            for segment, values in table.groupby(level="segment", sort=True)
        ]
    else:
        segments = [("", table)]

    rows = len(segments)
    fig = make_subplots(
        rows=rows,
        cols=1,
        subplot_titles=[title for title, _ in segments],
        vertical_spacing=min(0.15, 0.35 / rows),
    )
    for row, (_, values) in enumerate(segments, start=1):
        fig.add_trace(
            go.Heatmap(
                x=values.columns.to_list(),
                y=values.index.astype(str).to_list(),
                z=values.to_numpy(),
                coloraxis="coloraxis",
                texttemplate=value_format,
                textfont={"size": 12},
                hoverongaps=False,
                xgap=1,
                ygap=1,
                hovertemplate=(
                    "<b>Coorte</b> %{y}<br><b>Mês</b> %{x}<br>"
                    f"<b>Valor</b> {value_format}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )
        fig.update_xaxes(title_text="Meses desde a aquisição", dtick=1, row=row, col=1)
        fig.update_yaxes(title_text="Coorte de aquisição", autorange="reversed", row=row, col=1)

    fig.update_layout(
        height=750 if rows == 1 else 400 * rows,
        margin={"t": 40, "b": 30},
        coloraxis={
            "colorscale": color_palette,
            "cmin": 0,
            "cmax": 100 if percentage else table.max().max(),
            "showscale": False,
        },
    )
    st.plotly_chart(fig, width="stretch")


def main():
    st.set_page_config(page_title="Análise Cohort", layout="wide", page_icon="📈")
    st.title("📊 Análise de Retenção - Cohort")
    with st.expander("🤔 O que é a Análise Cohort?"):
        st.markdown("""
        A **Análise Cohort** agrupa usuários com características ou experiências comuns (por exemplo, data de cadastro, versão do produto utilizada ou campanha de marketing). Assim, você consegue acompanhar o comportamento desses "coortes" ao longo do tempo.

        **Que perguntas ela pode responder?**

        A Análise Cohort ajuda você a tomar decisões assertivas, respondendo questões críticas como:

        - 📌 Quando meus clientes estão abandonando o serviço?
        - 📌 Qual versão do produto gera mais engajamento?
        - 📌 Qual onboarding realmente aumenta a retenção?
        - 📌 Quais campanhas trazem usuários que ficam mais tempo?
        📌 Meu experimento recente teve o impacto esperado?

        Essas respostas afetam diretamente:

        - 📉 Sua taxa de churn
        - 📊 Sua previsibilidade de receita
        - 📈 O crescimento sustentável do seu negócio

        **A Ferramenta de Análise Cohort**

        Para facilitar esse processo, disponibilizamos aqui uma ferramenta gratuita em **Streamlit**:

        - ✅ Faça sua própria Análise Cohort
        - ✅ Use seus dados reais
        - ✅ Aplique segmentações personalizadas
        - ✅ Tudo no seu ritmo — sem precisar de conhecimento em código

        **Comece agora e tome decisões mais inteligentes baseadas em dados sólidos!**
        """)

    with st.sidebar:
        st.image(str(APP_DIR / "img" / "perfil.png"), width=150)
        st.link_button("Siga-me no LinkedIn", LINKEDIN_URL)
        st.divider()
        st.header("⚙️ Configurações")

        uploaded_file = st.file_uploader(
            "Carregar CSV",
            type=["csv"],
            help="Use um CSV UTF-8 com cabeçalho e campos separados por vírgula.",
        )
        try:
            df = load_data(uploaded_file)
        except (UnicodeDecodeError, ValueError) as error:
            st.error(f"Não foi possível ler o CSV. Confira a codificação e o separador. {error}")
            st.stop()
        except FileNotFoundError:
            st.error("O arquivo com os dados de exemplo não foi encontrado.")
            st.stop()

        if df.empty:
            st.warning("O arquivo está vazio. Carregue um CSV com pelo menos uma linha de dados.")
            st.stop()

        if uploaded_file is None:
            st.info("Usando dados de exemplo.")

        date_columns = {}
        for column in df.columns:
            parsed = parse_dates(df[column])
            if parsed.notna().mean() >= 0.5:
                date_columns[column] = parsed

        if not date_columns or len(df.columns) < 2:
            st.error("O CSV precisa de uma coluna de ID e outra com pelo menos 50% de datas válidas.")
            st.stop()

        st.subheader("Parâmetros")
        id_columns = [col for col in df.columns if df[col].notna().any()]
        default_id = find_default_id_column(id_columns, date_columns)
        user_id_col = st.selectbox(
            "Coluna de identificação do usuário/cliente:",
            id_columns,
            index=id_columns.index(default_id),
            key="user_id",
        )

        date_options = [col for col in date_columns if col != user_id_col]
        if not date_options:
            st.error("Selecione uma coluna de identificação diferente da coluna de data.")
            st.stop()
        default_date = next(
            (col for col in date_options if col.lower() in {"data", "date"}), date_options[0]
        )
        date_col = st.selectbox(
            "Coluna de data do comportamento analisado:",
            date_options,
            index=date_options.index(default_date),
            key="event_date",
        )

        df[date_col] = date_columns[date_col]
        valid = df[user_id_col].notna() & df[date_col].notna()
        discarded = int((~valid).sum())
        if discarded:
            st.warning(f"{discarded} linha(s) ignorada(s) por falta de ID ou data válida.")
        df = df.loc[valid]
        if df.empty:
            st.warning("Nenhuma linha tem ID e data válidos ao mesmo tempo.")
            st.stop()

        category_columns = [
            col
            for col in df.columns
            if col not in {user_id_col, date_col} and 0 < df[col].nunique() < 15
        ]
        segment_col = st.selectbox(
            "Segmentar por:",
            [None] + category_columns,
            format_func=lambda col: "Nenhum" if col is None else col,
            key="segment",
            help="Cada usuário entra na coorte do seu primeiro evento no segmento selecionado.",
        )

        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        selected_dates = st.date_input(
            "Intervalo de datas:",
            (min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if len(selected_dates) != 2:
            st.info("Selecione também a data final do intervalo.")
            st.stop()
        start_date, end_date = selected_dates

        st.subheader("Visualização")
        display_type = st.radio(
            "Tipo de exibição:", ["Percentual", "Quantidade"], horizontal=True, key="display_type"
        )
        color_palettes = sorted(named_colorscales())
        color_palette = st.selectbox(
            "Paleta de cores:",
            color_palettes,
            index=color_palettes.index("viridis"),
            format_func=str.capitalize,
            key="palette",
        )

        with st.expander("❓ Ajuda rápida"):
            st.markdown(
                "1. Carregue um CSV ou use os dados de exemplo.\n"
                "2. Selecione as colunas de ID e de data do evento.\n"
                "3. Ajuste o período, a segmentação e a visualização."
            )

    df = df.loc[df[date_col].dt.date.between(start_date, end_date)]
    if df.empty:
        st.warning("Nenhum evento no intervalo selecionado.")
        return

    with st.spinner("Gerando análise de cohort..."):
        retention, counts = preprocess_data(df, user_id_col, date_col, end_date, segment_col)
        follow_up = retention.iloc[:, 1:]
        avg_retention = follow_up.mean(axis=None) if not follow_up.empty else None
        users, period, average = st.columns(3)
        users.metric("Total de usuários", df[user_id_col].nunique())
        period.metric("Período analisado", f"{start_date:%d/%m/%Y} a {end_date:%d/%m/%Y}")
        average.metric(
            "Retenção média",
            f"{avg_retention:.1f}%" if pd.notna(avg_retention) else "N/D",
            help="Média das células observadas a partir do mês 1, incluindo retenção de 0%.",
        )

        with st.expander("🔍 Visualizar dados brutos"):
            st.dataframe(df.sort_values(date_col), height=250, width="stretch")

        plot_interactive_cohort(retention, counts, display_type, color_palette)


if __name__ == "__main__":
    main()
