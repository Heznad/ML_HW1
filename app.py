import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

st.set_page_config(
    page_title="Предсказание стоимости автомобиля",
    layout="wide"
)

st.title("Предсказание стоимости автомобиля")

st.write("Модель машинного обучения для оценки стоимости подержанных автомобилей.")

with open("model.pickle", "rb") as file:
    model_data = pickle.load(file)

model = model_data["model"]
encoder = model_data["encoder"]
cat_columns = model_data["cat_columns"]
feature_columns = model_data["feature_columns"]
encoded_columns = model_data["encoded_columns"]

df = pd.read_csv("train_processed.csv")

tab1, tab2, tab3 = st.tabs([
    "Анализ данных",
    "Предсказание стоимости",
    "Коэффициенты модели"
])

with tab1:
    st.header("Анализ данных")

    st.subheader("Общая информация")

    col1, col2, col3 = st.columns(3)

    col1.metric("Количество автомобилей", len(df))
    col2.metric("Количество признаков", df.shape[1] - 1)
    col3.metric("Медианная цена", f"{df['selling_price'].median():,.0f}")

    st.dataframe(df.head())

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Распределение стоимости")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=df, x="selling_price", bins=40, ax=ax)
        ax.set_xlabel("Стоимость автомобиля")
        ax.set_ylabel("Количество автомобилей")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Зависимость цены от мощности")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(
            data=df,
            x="max_power",
            y="selling_price",
            alpha=0.5,
            ax=ax
        )
        ax.set_xlabel("Максимальная мощность")
        ax.set_ylabel("Стоимость автомобиля")
        st.pyplot(fig)
        plt.close(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Стоимость по типу коробки передач")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(
            data=df,
            x="transmission",
            y="selling_price",
            ax=ax
        )
        ax.set_yscale("log")
        ax.set_xlabel("Тип коробки передач")
        ax.set_ylabel("Стоимость автомобиля")
        st.pyplot(fig)
        plt.close(fig)

    with col4:
        st.subheader("Матрица корреляций")

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(
            df.corr(numeric_only=True),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            ax=ax
        )
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    st.header("Предсказание стоимости")
    st.write("Введите характеристики автомобиля")

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Год выпуска", min_value=1983,
            max_value=2020, value=2014
        )

        km_driven = st.number_input(
            "Пробег (км)", min_value=0, value=70000
        )

        mileage = st.number_input(
            "Топливная экономичность",
            min_value=0.0, value=19.37
        )

        engine = st.number_input(
            "Объём двигателя (см³)",
            min_value=1, value=1248
        )

        max_power = st.number_input(
            "Максимальная мощность (л.с.)",
            min_value=0.0, value=81.86
        )

    with col2:
        fuel = st.selectbox(
            "Тип топлива", sorted(df["fuel"].unique())
        )

        seller_type = st.selectbox(
            "Тип продавца", sorted(df["seller_type"].unique())
        )

        transmission = st.selectbox(
            "Коробка передач", sorted(df["transmission"].unique())
        )

        owner = st.selectbox(
            "Категория владельца", sorted(df["owner"].unique())
        )

        seats = st.selectbox(
            "Количество мест", sorted(df["seats"].unique())
        )

    if st.button("Предсказать стоимость"):

        # Создаём DataFrame с характеристиками автомобиля
        input_data = pd.DataFrame({
            "year": [year],
            "km_driven": [km_driven],
            "mileage": [mileage],
            "engine": [engine],
            "max_power": [max_power],
            "fuel": [fuel],
            "seller_type": [seller_type],
            "transmission": [transmission],
            "owner": [owner],
            "seats": [seats]
        })

        input_data = input_data[feature_columns]

        # OneHot-кодирование
        encoded = encoder.transform(input_data[cat_columns])

        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()

        encoded_df = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(cat_columns)
        )

        # Объединение числовых и категориальных признаков
        input_encoded = pd.concat([
            input_data.drop(columns=cat_columns),
            encoded_df
        ], axis=1)

        # Восстанавливаем порядок столбцов
        input_encoded = input_encoded[encoded_columns]

        # Предсказание
        prediction = model.predict(input_encoded)[0]

        st.success(f"Предполагаемая стоимость: {prediction:,.2f}")

with tab3:
    st.header("Коэффициенты модели Ridge")

    # Получаем коэффициенты обученной модели
    coefficients = pd.DataFrame({
        "feature": encoded_columns,
        "coefficient": model.named_steps["ridge"].coef_
    })

    # Сортируем по абсолютному значению
    coefficients["importance"] = coefficients["coefficient"].abs()

    coefficients = coefficients.sort_values(
        by="importance", ascending=False
    )

    st.dataframe(coefficients)

    # Визуализация коэффициентов
    fig, ax = plt.subplots(figsize=(12, 8))

    sns.barplot(
        data=coefficients,
        x="coefficient",
        y="feature",
        ax=ax
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_title("Коэффициенты Ridge-регрессии")
    ax.set_xlabel("Значение коэффициента")
    ax.set_ylabel("Признак")

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Положительные коэффициенты увеличивают предсказанную "
        "стоимость автомобиля, отрицательные — уменьшают "
        "при прочих равных условиях."
    )

    st.info(
        f"Признак с наибольшим весом: "
        f"{coefficients.iloc[0]['feature']}"
    )