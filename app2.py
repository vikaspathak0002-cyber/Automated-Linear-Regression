import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Linear Regression (Summation Formula)", layout="wide")
st.title("Linear Regression WebApp — Summation Formula")

st.sidebar.header("Data Input")
mode = st.sidebar.radio("Choose Data Input Method", ["Upload CSV", "Manual Input (Table)", "Example Data"])

if mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
            st.stop()
    else:
        st.warning("Please upload a CSV file")
        st.stop()

elif mode == "Example Data":
    rng = np.random.default_rng(42)
    X = np.arange(1, 21)
    y = 3.5 * X + 7 + rng.normal(0, 5, size=X.shape[0])
    df = pd.DataFrame({"X": X, "Y": y})
    st.info("Example dataset loaded (X, Y)")

else:  # Manual Input via editable table
    st.subheader("Manual Data Entry (Editable Table)")
    default_data = pd.DataFrame({"X": [1.0, 2.0, 3.0], "Y": [2.0, 4.0, 6.0]})
    df = st.data_editor(default_data, num_rows="dynamic", use_container_width=True)

st.subheader("Data Preview")
st.dataframe(df.head(20))

if df.empty or df.shape[1] < 2:
    st.error("At least 2 columns are required (X and Y)")
    st.stop()

if mode == "Upload CSV":
    st.markdown("---")
    st.subheader("Select Columns: X and Y")
    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("Select X column", options=df.columns, index=0)
    with col2:
        y_col = st.selectbox("Select Y column", options=df.columns, index=1 if df.shape[1] > 1 else 0)

    if x_col == y_col:
        st.error("X and Y must be different columns")
        st.stop()

    X_raw = pd.to_numeric(df[x_col], errors="coerce")
    Y_raw = pd.to_numeric(df[y_col], errors="coerce")
else:
    X_raw = pd.to_numeric(df["X"], errors="coerce")
    Y_raw = pd.to_numeric(df["Y"], errors="coerce")

mask = ~(X_raw.isna() | Y_raw.isna())
X = X_raw[mask].astype(float).to_numpy()
Y = Y_raw[mask].astype(float).to_numpy()

if X.size < 2:
    st.error("Not enough valid numeric data — need at least 2 points")
    st.stop()

n = X.size
sum_x = float(np.sum(X))
sum_y = float(np.sum(Y))
sum_xy = float(np.sum(X * Y))
sum_x2 = float(np.sum(X * X))

den = (n * sum_x2 - (sum_x ** 2))
if den == 0:
    st.error("Denominator became zero — all X values might be identical")
    st.stop()

m = (n * sum_xy - sum_x * sum_y) / den
b = (sum_y - m * sum_x) / n

Y_hat = m * X + b
ss_res = float(np.sum((Y - Y_hat) ** 2))
ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

st.markdown("---")
st.subheader("Summation Formula Result")
st.success(f"Slope (m): {m:.6f}  |  Intercept (b): {b:.6f}")
st.info(f"Model:  y = {m:.6f} * x + {b:.6f}")
if not np.isnan(r2):
    st.caption(f"R² = {r2:.6f}")

# Prepare results DataFrame for download
results_df = pd.DataFrame({
    "Metric": ["Slope (m)", "Intercept (b)", "R²"],
    "Value": [m, b, r2]
})

st.download_button(
    label="Download Model Results as CSV",
    data=results_df.to_csv(index=False).encode("utf-8"),
    file_name="linear_regression_results.csv",
    mime="text/csv"
)

st.download_button(
    label="Download Input Data as CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="input_data.csv",
    mime="text/csv"
)

st.subheader("Scatter + Best-fit Line")
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X, Y, label="Data")
x_line = np.linspace(np.min(X), np.max(X), 200)
y_line = m * x_line + b
ax.plot(x_line, y_line, label="Fit: y = m x + b", color="red")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.legend()
st.pyplot(fig, use_container_width=True)

st.markdown("---")
st.subheader("Prediction")
pred_x = st.number_input("Enter a value for X", value=float(np.round(np.mean(X), 2)))
pred_y_manual = st.number_input("Enter actual Y (optional, for comparison)", value=0.0)
if st.button("Predict"):
    pred_y = m * pred_x + b
    st.success(f"Predicted Y:  {pred_y:.6f}")
    if pred_y_manual != 0.0:
        st.info(f"Given Y: {pred_y_manual}, Prediction Error: {abs(pred_y_manual - pred_y):.6f}")
