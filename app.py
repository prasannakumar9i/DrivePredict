import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from model import train_model, predict_driver

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Driving Style Clustering",
    layout="wide"
)

st.title("🚗 Smart Driving Style Prediction System")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.header("⚙ Settings")

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# -------------------------------------------------
# FILE UPLOAD
# -------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    required_cols = ['speed', 'acceleration', 'braking']

    if all(col in data.columns for col in required_cols):

        # Train model
        results = train_model(
            data,
            test_size=test_size,
            random_state=random_state
        )

        data = results["data"]
        model = results["model"]
        scaler = results["scaler"]
        accuracy = results["accuracy"]

        # -------------------------------------------------
        # TABS
        # -------------------------------------------------
        tab1, tab2, tab3 = st.tabs([
            "📊 Data",
            "📈 Visualizations",
            "🤖 Predictions"
        ])

        # =================================================
        # TAB 1
        # =================================================
        with tab1:

            st.subheader("Dataset Preview")

            st.dataframe(data)

            st.metric(
                label="Model Accuracy",
                value=f"{accuracy*100:.2f}%"
            )

            st.subheader("Summary Statistics")

            st.write(data.describe())

        # =================================================
        # TAB 2
        # =================================================
        with tab2:

            st.subheader("📈 Speed vs Acceleration")

            fig1 = px.scatter(
                data,
                x='speed',
                y='acceleration',
                color='Prediction Label',
                size='braking',
                hover_data=['Driver Score'],
                template='plotly_dark'
            )

            st.plotly_chart(fig1, use_container_width=True)

            # 3D CHART
            st.subheader("🌐 3D Driving Visualization")

            fig2 = px.scatter_3d(
                data,
                x='speed',
                y='acceleration',
                z='braking',
                color='Prediction Label',
                template='plotly_dark'
            )

            st.plotly_chart(fig2, use_container_width=True)

            # HISTOGRAM
            st.subheader("📊 Speed Distribution")

            fig3 = px.histogram(
                data,
                x='speed',
                color='Prediction Label',
                nbins=20,
                template='plotly_dark'
            )

            st.plotly_chart(fig3, use_container_width=True)

            # BOX PLOT
            st.subheader("🏆 Driver Score Distribution")

            fig4 = px.box(
                data,
                x='Prediction Label',
                y='Driver Score',
                color='Prediction Label',
                template='plotly_dark'
            )

            st.plotly_chart(fig4, use_container_width=True)

            # GAUGE CHART
            st.subheader("🚦 Average Driver Score")

            avg_score = data['Driver Score'].mean()

            fig5 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=avg_score,
                title={'text': "Average Driver Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "green"}
                }
            ))

            st.plotly_chart(fig5, use_container_width=True)

        # =================================================
        # TAB 3
        # =================================================
        with tab3:

            st.subheader("🔮 Real-Time Driving Prediction")

            col1, col2, col3 = st.columns(3)

            with col1:
                speed = st.slider("Speed", 0, 150, 60)

            with col2:
                acceleration = st.slider(
                    "Acceleration",
                    0.0,
                    5.0,
                    2.0
                )

            with col3:
                braking = st.slider(
                    "Braking",
                    0.0,
                    5.0,
                    1.0
                )

            prediction, score = predict_driver(
                model,
                scaler,
                speed,
                acceleration,
                braking
            )

            if prediction == 0:
                st.success("🌿 Eco-Friendly Driver")
            else:
                st.error("🚗 Aggressive Driver")

            st.subheader("🏆 Driver Score")

            st.metric(
                label="Score",
                value=f"{score:.2f}"
            )

            # RADAR CHART
            st.subheader("📡 Driver Behavior Radar")

            radar_df = pd.DataFrame(dict(
                r=[speed, acceleration*20, braking*20],
                theta=['Speed', 'Acceleration', 'Braking']
            ))

            fig6 = px.line_polar(
                radar_df,
                r='r',
                theta='theta',
                line_close=True,
                template='plotly_dark'
            )

            fig6.update_traces(fill='toself')

            st.plotly_chart(fig6, use_container_width=True)

        # DOWNLOAD
        csv = data.to_csv(index=False).encode('utf-8')

        st.download_button(
            "📥 Download Results",
            csv,
            "driving_results.csv",
            "text/csv"
        )

    else:
        st.error(
            "CSV must contain: speed, acceleration, braking"
        )   