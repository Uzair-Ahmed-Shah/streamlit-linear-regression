import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error
import time

st.set_page_config(page_title="Linear Regression Visualizer", layout="wide")

st.title("Interactive Linear Regression Visualizer")
st.markdown("Explore how Linear Regression learns, fits data, and minimizes error using Gradient Descent.")

st.sidebar.header("Data & Model Controls")

dataset_type = st.sidebar.selectbox("Dataset Selection", ["Clean Linear", "Noisy Linear", "Custom (Playground)"])
noise_level = st.sidebar.slider("Noise Level", 0.0, 50.0, 10.0, step=1.0, help="Add variance to the dataset.")
add_outliers = st.sidebar.toggle("Add Outliers", False, help="Inject extreme values into the dataset.")

st.sidebar.divider()
st.sidebar.subheader("Model Parameters")
m_slider = st.sidebar.slider("Slope (m)", -10.0, 10.0, 1.0, step=0.1)
b_slider = st.sidebar.slider("Intercept (b)", -50.0, 50.0, 0.0, step=1.0)

st.sidebar.divider()
st.sidebar.subheader("Gradient Descent Settings")
learning_rate = st.sidebar.slider("Learning Rate (\u03B1)", 0.0001, 0.1, 0.01, step=0.0005, format="%.4f")
num_iterations = st.sidebar.slider("Max Iterations", 10, 500, 100, step=10)

@st.cache_data
def generate_data(dataset_type, noise_level, add_outliers):
    np.random.seed(42)
    X = np.linspace(0, 10, 50)
    
    if dataset_type == "Clean Linear":
        true_m, true_b = 3.0, 5.0
        y = true_m * X + true_b
    elif dataset_type == "Noisy Linear":
        true_m, true_b = 3.0, 5.0
        noise = np.random.normal(0, noise_level, size=X.shape)
        y = true_m * X + true_b + noise
    else: # Custom
        true_m, true_b = np.random.uniform(-5, 5), np.random.uniform(-10, 10)
        noise = np.random.normal(0, noise_level, size=X.shape)
        y = true_m * X + true_b + noise

    if add_outliers:
        num_outliers = 5
        outlier_indices = np.random.choice(len(X), num_outliers, replace=False)
        y[outlier_indices] += np.random.choice([-1, 1], num_outliers) * np.random.uniform(50, 100, num_outliers)
        
    return X, y

X, y = generate_data(dataset_type, noise_level, add_outliers)

y_pred = m_slider * X + b_slider
current_mse = mean_squared_error(y, y_pred)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data & Line Fit", 
    "2. Error Visualization", 
    "3. Loss Landscape", 
    "4. Gradient Descent", 
    "5. LR Experiments", 
    "6. Noise & Robustness"
])

with tab1:
    st.header("Data Distribution & Line Fitting")
    st.markdown("**Concept:** Linear Regression assumes $y = mx + b$. Find the best line that explains the data.")
    st.caption("Change the slope (m) and intercept (b) in the sidebar to manually fit the line.")
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X, y, color='blue', label='Data Points', alpha=0.7)
    ax.plot(X, y_pred, color='red', label=f'Model: y = {m_slider:.1f}x + {b_slider:.1f}', linewidth=2)
    ax.set_xlabel('X')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    st.pyplot(fig)


with tab2:
    st.header("Error / Loss Function (MSE)")
    st.markdown("**Concept:** Mean Squared Error (MSE) measures how far predictions are from actual values. The goal is to minimize MSE.")
    st.metric("Current Mean Squared Error (MSE)", f"{current_mse:.2f}")
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X, y, color='blue', label='Data Points', alpha=0.7)
    ax.plot(X, y_pred, color='red', label='Regression Line', linewidth=2)
    
    for i in range(len(X)):
        ax.plot([X[i], X[i]], [y[i], y_pred[i]], color='gray', linestyle='dotted', alpha=0.6)
        
    ax.set_xlabel('X')
    ax.set_ylabel('y')
    ax.set_title("Visualizing Residuals (Errors)")
    ax.legend()
    st.pyplot(fig)


with tab3:
    st.header("Loss Surface (Parameter Space)")
    st.markdown("**Concept:** The loss surface shows how MSE changes across different values of $m$ and $b$. The lowest point is the optimal solution.")
    
    m_vals = np.linspace(-10, 10, 50)
    b_vals = np.linspace(-50, 50, 50)
    M, B = np.meshgrid(m_vals, b_vals)
    Z = np.zeros_like(M)
    
    for i in range(len(m_vals)):
        for j in range(len(b_vals)):
            preds = M[j, i] * X + B[j, i]
            Z[j, i] = np.mean((y - list(preds))**2)
            
    fig = go.Figure(data=[go.Surface(z=Z, x=m_vals, y=b_vals, colorscale='Viridis', opacity=0.8)])
    
    fig.add_trace(go.Scatter3d(
        x=[m_slider], y=[b_slider], z=[current_mse],
        mode='markers', marker=dict(size=10, color='red', symbol='cross'),
        name='Current Parameters'
    ))
    
    fig.update_layout(
        title='MSE Loss Surface',
        scene=dict(
            xaxis_title='Slope (m)',
            yaxis_title='Intercept (b)',
            zaxis_title='MSE'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    st.plotly_chart(fig, use_container_width=True)


with tab4:
    st.header("Gradient Descent (Optimization Process)")
    st.markdown("**Concept:** Gradient descent iteratively updates parameters to find the minimum of the loss function.")
    
    run_gd = st.button("Run Gradient Descent Animation")
    
    if run_gd:
        ms, bs, losses = [m_slider], [b_slider], [current_mse]
        m, b = m_slider, b_slider
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        plot_spot = st.empty()
        
        for i in range(num_iterations):
            y_p = m * X + b
            dm = (-2/len(X)) * np.sum(X * (y - y_p))
            db = (-2/len(X)) * np.sum(y - y_p)
            
            m = m - learning_rate * dm
            b = b - learning_rate * db
            
            loss = np.mean((y - (m * X + b))**2)
            ms.append(m)
            bs.append(b)
            losses.append(loss)
            
            if i % max(1, num_iterations // 20) == 0 or i == num_iterations - 1:
                progress_bar.progress((i + 1) / num_iterations)
                status_text.text(f"Iteration {i+1}/{num_iterations} | MSE: {loss:.2f} | m: {m:.2f} | b: {b:.2f}")
                
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.scatter(X, y, color='blue', alpha=0.5)
                ax.plot(X, m * X + b, color='red', linewidth=2)
                ax.set_title(f"Gradient Descent Step {i+1}")
                plot_spot.pyplot(fig)
                plt.close(fig)
                time.sleep(0.05)
                
        st.success(f"Converged to m={m:.2f}, b={b:.2f} with MSE={loss:.2f}")

with tab5:
    st.header("Learning Rate & Convergence Behavior")
    st.markdown("**Concept:** The learning rate controls the step size in gradient descent. Too small = slow convergence, too large = divergence.")
    
    st.caption("Comparing different learning rates over 50 iterations.")
    rates_to_test = [0.001, 0.01, 0.05]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for lr in rates_to_test:
        m, b = 0.0, 0.0  # start from 0 for comparison
        losses = []
        for _ in range(50):
            y_p = m * X + b
            loss = np.mean((y - y_p)**2)
            losses.append(loss)
            
            dm = (-2/len(X)) * np.sum(X * (y - y_p))
            db = (-2/len(X)) * np.sum(y - y_p)
            
            m -= lr * dm
            b -= lr * db
            
        ax.plot(range(50), losses, label=f"LR = {lr}")
        
    ax.set_xlabel("Iterations")
    ax.set_ylabel("MSE (Log Scale)")
    ax.set_yscale("log")
    ax.set_title("Loss Curve using different Learning Rates")
    ax.legend()
    st.pyplot(fig)

with tab6:
    st.header("Effect of Noise & Outliers")
    st.markdown("**Concept:** Linear regression is sensitive to outliers because it minimizes *squared* error, penalizing large deviations heavily.")
    st.info("Toggle 'Add Outliers' or increase 'Noise Level' in the sidebar to see how the optimal line shifts.")
    
    m_opt, b_opt = np.polyfit(X, y, 1)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X, y, color='blue', label='Current Data', alpha=0.7)
    
    if add_outliers:
        ax.scatter(X[y > (m_opt*X + b_opt + 30)], y[y > (m_opt*X + b_opt + 30)], 
                   color='red', s=100, facecolors='none', label='Potential Outliers')
    
    ax.plot(X, m_opt * X + b_opt, color='green', label=f'Best Fit (m={m_opt:.1f}, b={b_opt:.1f})', linewidth=2.5)
    ax.plot(X, m_slider * X + b_slider, color='red', linestyle='--', label='Your Fit', alpha=0.7)
    
    ax.set_xlabel("X")
    ax.set_ylabel("y")
    ax.legend()
    st.pyplot(fig)

