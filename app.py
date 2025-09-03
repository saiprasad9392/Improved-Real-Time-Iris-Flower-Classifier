import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title='Improved Real-Time Iris Classifier', page_icon='🌸', layout='wide')

# Load and cache the iris dataset
@st.cache_data
def load_data():
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df, data

df, data = load_data()

# Train and cache the model
@st.cache_resource
def train_model():
    rf = RandomForestClassifier()
    rf.fit(df.iloc[:, :-1], df['target'])
    return rf

model = train_model()

# Sidebar for user input features
st.sidebar.header('Input Features')
def user_input_features():
    sepal_length = st.sidebar.slider('Sepal length (cm)', float(df['sepal length (cm)'].min()), float(df['sepal length (cm)'].max()), float(df['sepal length (cm)'].mean()))
    sepal_width  = st.sidebar.slider('Sepal width (cm)', float(df['sepal width (cm)'].min()), float(df['sepal width (cm)'].max()), float(df['sepal width (cm)'].mean()))
    petal_length = st.sidebar.slider('Petal length (cm)', float(df['petal length (cm)'].min()), float(df['petal length (cm)'].max()), float(df['petal length (cm)'].mean()))
    petal_width  = st.sidebar.slider('Petal width (cm)', float(df['petal width (cm)'].min()), float(df['petal width (cm)'].max()), float(df['petal width (cm)'].mean()))
    return np.array([[sepal_length, sepal_width, petal_length, petal_width]])

input_df = user_input_features()

# Predict with the model (can be replaced by API call for larger models)
prediction = model.predict(input_df)[0]
prediction_proba = model.predict_proba(input_df)[0]

st.title('🌸 Improved Real-Time Iris Flower Classifier')
st.write("Enter flower measurements on the left to see predictions and dynamic visualizations.")

# Display prediction results
st.metric("Predicted Class", data.target_names[prediction])
st.bar_chart(pd.DataFrame([prediction_proba], columns=data.target_names))

# Auto refresh every 3 seconds, max 100 times
count = st_autorefresh(interval=3000, limit=100, key="iris_refresh")

st.markdown("### Live Data Visualization")

@st.cache_data
def sample_data():
    # Sample 50 data points for plotting to optimize performance
    return df.sample(50, random_state=count)

iris_sample = sample_data()

fig = px.scatter(
    iris_sample,
    x="sepal length (cm)",
    y="sepal width (cm)",
    color=iris_sample['target'].map(lambda x: data.target_names[x]),
    title=f"Sample of Iris Sepal Dimensions (refresh count: {count})",
    labels={"color": "Species"}
)

st.plotly_chart(fig, use_container_width=True)
st.dataframe(iris_sample)
