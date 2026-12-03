import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st


def haversine_distance(lat1, lon1, lat2, lon2):
    """Oblicza odległość w km między klientem a sklepem (wzór Haversine'a)."""
    R = 6371.0

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


@st.cache_resource
def load_artifacts():
    """Wczytuje zapisany model, skaler i listę kolumn z plików .pkl."""
    model = joblib.load("najlepszy_model_transakcje_cb.pkl")
    skaler = joblib.load("skaler.pkl")
    kolumny_treningowe = joblib.load("kolumny_treningowe.pkl")
    return model, skaler, kolumny_treningowe


def predict_transaction(dane_surowe, model, skaler, kolumny_treningowe):
    data_zakupu = pd.to_datetime(dane_surowe["purchase_date"])
    data_aktywacji = pd.to_datetime(dane_surowe["first_active_month"], format="%Y-%m")
    godzina_zakupu = int(dane_surowe["purchase_hour"])

    df = pd.DataFrame([{
        "purchase_amount": dane_surowe["purchase_amount"],
        "fico_score": dane_surowe["fico_score"],
        "age": dane_surowe["age"],
        "purchase_hour": godzina_zakupu,
        "purchase_day_of_week": data_zakupu.dayofweek,
        "purchase_month": data_zakupu.month,
        "card_age_months": (data_zakupu.to_period("M") - data_aktywacji.to_period("M")).n,
        "cum_transaction_count": dane_surowe["cum_transaction_count"],
        "total_card_transactions": dane_surowe["total_card_transactions"],
        "distance_km": haversine_distance(
            dane_surowe["lat_c"],
            dane_surowe["lon_c"],
            dane_surowe["lat_m"],
            dane_surowe["lon_m"],
        ),
        "signature_provided": dane_surowe["signature_provided"],
    }])

    kategorie = pd.DataFrame([{
        "reward_program": dane_surowe["reward_program"],
        "item_category": dane_surowe["item_category"],
        "subsector_description": dane_surowe["subsector_description"],
    }])
    kategorie_zakodowane = pd.get_dummies(kategorie)
    df = pd.concat([df, kategorie_zakodowane], axis=1)

    df = df.reindex(columns=kolumny_treningowe, fill_value=0)

    num_cols = [
        "purchase_amount",
        "fico_score",
        "age",
        "card_age_months",
        "cum_transaction_count",
        "total_card_transactions",
        "distance_km",
    ]
    df[num_cols] = skaler.transform(df[num_cols])

    return model.predict(df)[0]


def main():
    st.set_page_config(page_title="System Oceny Ryzyka Transakcji", layout="centered")
    st.title("System Oceny Ryzyka Transakcji")
    st.write("Wypełnij dane transakcji, aby sprawdzić decyzję modelu.")

    try:
        model, skaler, kolumny_treningowe = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Nie znaleziono plików .pkl w tym folderze. "
            "Upewnij się, że obok tego pliku znajdują się: "
            "`najlepszy_model_transakcje_cb.pkl`, `skaler.pkl` oraz `kolumny_treningowe.pkl`."
        )
        return

    # Wyciągamy dostępne podsektory automatycznie z kolumny_treningowe.pkl
    subsectors = sorted([
        col.replace("subsector_description_", "")
        for col in kolumny_treningowe
        if col.startswith("subsector_description_")
    ])
    subsectors_options = ["(inny / domyślny)"] + subsectors

    with st.form("transaction_form"):
        col1, col2 = st.columns(2)

        with col1:
            purchase_amount = st.number_input("Kwota transakcji", value=150.50, step=0.01)
            fico_score = st.number_input("FICO Score klienta", min_value=300, max_value=850, value=700, step=1)
            age = st.number_input("Wiek klienta", min_value=18, max_value=120, value=32, step=1)
            purchase_date = st.date_input("Data zakupu", value=datetime.date(2017, 1, 26))
            purchase_hour = st.slider("Godzina zakupu (0-23)", min_value=0, max_value=23, value=14)
            first_active_month = st.text_input("Miesiąc aktywacji karty (YYYY-MM)", value="2016-04")
            cum_transaction_count = st.number_input("Numer obecnej transakcji klienta", min_value=1, value=1, step=1)
            total_card_transactions = st.number_input("Całkowita liczba transakcji klienta", min_value=1, value=1, step=1)

        with col2:
            lat_c = st.number_input("Szerokość geogr. klienta (lat)", value=40.712, format="%.4f")
            lon_c = st.number_input("Długość geogr. klienta (lon)", value=-74.006, format="%.4f")
            lat_m = st.number_input("Szerokość geogr. sklepu (lat)", value=40.730, format="%.4f")
            lon_m = st.number_input("Długość geogr. sklepu (lon)", value=-73.990, format="%.4f")
            signature_provided = st.selectbox(
                "Czy dostarczono podpis fizyczny?",
                options=[0, 1],
                format_func=lambda x: "Tak (1)" if x == 1 else "Nie (0)",
            )
            reward_program = st.selectbox(
                "Program lojalnościowy",
                options=["cash_back", "travel", "dining_entertainment"],
            )
            item_category = st.selectbox("Kategoria przedmiotu", options=["A", "B", "C", "D"])
            subsector_description = st.selectbox("Opis podsektora", options=subsectors_options)

        submitted = st.form_submit_button("Sprawdź transakcję")

    if submitted:
        dane = {
            "purchase_amount": float(purchase_amount),
            "fico_score": int(fico_score),
            "age": int(age),
            "purchase_date": str(purchase_date),
            "purchase_hour": int(purchase_hour),
            "first_active_month": first_active_month.strip(),
            "cum_transaction_count": int(cum_transaction_count),
            "total_card_transactions": int(total_card_transactions),
            "lat_c": float(lat_c),
            "lon_c": float(lon_c),
            "lat_m": float(lat_m),
            "lon_m": float(lon_m),
            "signature_provided": int(signature_provided),
            "reward_program": reward_program,
            "item_category": item_category,
            "subsector_description": "" if subsector_description == "(inny / domyślny)" else subsector_description,
        }

        try:
            wynik = predict_transaction(dane, model, skaler, kolumny_treningowe)
            st.subheader("Wynik analizy")
            if wynik == 1:
                st.success("Decyzja modelu: TRANSAKCJA ZAAKCEPTOWANA (1) - Niskie ryzyko.")
            else:
                st.error("Decyzja modelu: TRANSAKCJA ODRZUCONA (0) - Wykryto anomalię.")
        except ValueError as e:
            st.error(f"Błąd formatu danych (sprawdź miesiąc aktywacji w formacie YYYY-MM): {e}")


if __name__ == "__main__":
    main()
