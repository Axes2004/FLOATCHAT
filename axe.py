import streamlit as st
import plotly.express as px
import pandas as pd

# Dummy function to simulate chatbot response and data output
def chatbot_response(user_input):
    # Example: respond based on keywords
    if "temperature" in user_input.lower():
        # Dummy data for plotting
        data = pd.DataFrame({
            "latitude": [10, 15, 20, 25],
            "longitude": [70, 75, 80, 85],
            "temperature": [28, 29, 30, 31]
        })
        response = "Here is the temperature profile for selected ARGO floats."
        return response, data
    else:
        response = "Sorry, I can only provide temperature profiles in this demo."
        return response, None

# Streamlit UI
st.title("Marine Data Chatbot with Plotly Visualization")

user_input = st.text_input("Ask a question about marine data:")

if user_input:
    response_text, plot_data = chatbot_response(user_input)
    st.markdown(f"🤖 **Chatbot:** {response_text}")

    if plot_data is not None:
        fig = px.scatter_geo(
            plot_data,
            lat="latitude",
            lon="longitude",
            color="temperature",
            color_continuous_scale="RdYlBu_r",
            size="temperature",
            projection="natural earth",
            title="Temperature Profile - ARGO Floats"
        )
        st.plotly_chart(fig, use_container_width=True)
