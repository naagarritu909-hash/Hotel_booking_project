import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Hotel Booking Predictor",
    page_icon="🏨",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = joblib.load("hotel_booking_model.pkl")
    columns = joblib.load("feature_columns.pkl")
    return model, columns

@st.cache_data
def load_data():
    df = pd.read_csv("hotel_bookings.csv")

    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(-1)
    df["children"] = df["children"].fillna(0)

    return df

model, columns = load_model()
df = load_data()

st.title("🏨 Hotel Booking Cancellation Predictor")
st.write("Predict whether a customer will cancel their hotel booking.")

st.divider()

with st.form("booking_form"):

    st.subheader("🏨 Hotel Information")

    col1, col2 = st.columns(2)

    with col1:
        hotel = st.selectbox(
            "Hotel Type",
            sorted(df["hotel"].unique())
        )

        lead_time = st.number_input(
            "Lead Time (Days)",
            min_value=0,
            max_value=1000,
            value=30
        )

        deposit_type = st.selectbox(
            "Deposit Type",
            sorted(df["deposit_type"].unique())
        )

    with col2:
        arrival_month = st.selectbox(
            "Arrival Month",
            [
                "January", "February", "March",
                "April", "May", "June",
                "July", "August", "September",
                "October", "November", "December"
            ]
        )

        market_segment = st.selectbox(
            "Market Segment",
            sorted(df["market_segment"].unique())
        )

        customer_type = st.selectbox(
            "Customer Type",
            sorted(df["customer_type"].unique())
        )

    st.divider()
    st.subheader("👨‍👩‍👧 Guest Information")

    col3, col4, col5 = st.columns(3)

    with col3:
        adults = st.number_input(
            "Adults", min_value=1, max_value=10, value=2
        )

        children = st.number_input(
            "Children", min_value=0, max_value=10
        )

    with col4:
        weekend_nights = st.number_input(
            "Weekend Nights", min_value=0, max_value=30
        )

        week_nights = st.number_input(
            "Week Nights", min_value=0, max_value=60, value=2
        )

    with col5:
        previous_cancellations = st.number_input(
            "Previous Cancellations",
            min_value=0,
            max_value=30
        )

        special_requests = st.number_input(
            "Special Requests",
            min_value=0,
            max_value=10
        )

    st.divider()
    st.subheader("💰 Booking Details")

    col6, col7 = st.columns(2)

    with col6:
        adr = st.number_input(
            "Average Daily Rate",
            min_value=0.0,
            value=100.0
        )

    with col7:
        parking = st.number_input(
            "Required Parking Spaces",
            min_value=0,
            max_value=10
        )

    submitted = st.form_submit_button(
        "🔮 Predict Cancellation",
        use_container_width=True
    )

if submitted:

    # Create a representative booking using dataset defaults
    row = {}

    excluded = {
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "company",
        "country"
    }

    for col in df.columns:
        if col in excluded:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            row[col] = df[col].median()
        else:
            row[col] = df[col].mode().iloc[0]

    # Replace defaults with user inputs
    row.update({
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival_month,
        "deposit_type": deposit_type,
        "market_segment": market_segment,
        "customer_type": customer_type,
        "adults": adults,
        "children": children,
        "stays_in_weekend_nights": weekend_nights,
        "stays_in_week_nights": week_nights,
        "previous_cancellations": previous_cancellations,
        "total_of_special_requests": special_requests,
        "adr": adr,
        "required_car_parking_spaces": parking
    })

    input_df = pd.DataFrame([row])

    # Match the label encoding in your original notebook
    label_columns = [
        "meal",
        "distribution_channel",
        "reserved_room_type",
        "assigned_room_type",
        "customer_type"
    ]

    for col in label_columns:
        encoder = LabelEncoder()
        encoder.fit(df[col].astype(str))
        input_df[col] = encoder.transform(
            input_df[col].astype(str)
        )

    # Match the one-hot encoding in your notebook
    input_df = pd.get_dummies(
        input_df,
        columns=[
            "deposit_type",
            "market_segment",
            "arrival_date_month",
            "hotel"
        ],
        dtype=int
    )

    # Align the input with the trained model
    input_df = input_df.reindex(
        columns=columns,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    cancel_index = list(model.classes_).index(1)
    cancellation_probability = probability[cancel_index]

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ Booking Likely to Be Cancelled")
    else:
        st.success("✅ Booking Likely to Be Confirmed")

    st.metric(
        "Cancellation Probability",
        f"{cancellation_probability * 100:.2f}%"
    )

    st.progress(float(cancellation_probability))

    st.caption(
        "This is a model estimate, not a guarantee. "
        "Fields not included in the form use dataset defaults."
    ) 