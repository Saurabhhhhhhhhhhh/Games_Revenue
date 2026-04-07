import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import io
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="🎮 Game Sales Predictor", page_icon="🎮", layout="wide")
st.title("🎮 Game Sales & Revenue Predictor")
st.markdown("Upload vgchartz.csv to explore trends, train a model, and predict sales categories.")

st.sidebar.header("⚙️ Model Settings")
test_size    = st.sidebar.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)
n_estimators = st.sidebar.slider("Random Forest Trees", 50, 500, 100, 50)

def sales_category(sales):
    if sales >= 1.0:
        return 'High'
    elif sales >= 0.2:
        return 'Medium'
    else:
        return 'Low'

for key, val in [("model", None), ("model_bytes", None), ("trained", False),
                 ("feature_cols", None), ("encoders", None), ("unique_vals", None),
                 ("critic_col", None)]:
    if key not in st.session_state:
        st.session_state[key] = val

st.header("1️⃣  Upload Dataset")
uploaded = st.file_uploader("Upload vgchartz.csv", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded, encoding='utf-8', on_bad_lines='skip')
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    st.success(f"✅ Loaded {len(df):,} rows × {df.shape[1]} columns")
    st.write("**Columns found:**", list(df.columns))

    with st.expander("🔍 Preview raw data"):
        st.dataframe(df.head(20))

    sales_col = None
    for candidate in ['total_sales', 'global_sales', 'total_shipped', 'sales']:
        if candidate in df.columns:
            sales_col = candidate
            break

    if sales_col is None:
        st.error("❌ Could not find a sales column. Columns: " + str(list(df.columns)))
        st.stop()

    st.info(f"📊 Using **'{sales_col}'** as the sales column")

    genre_col     = next((c for c in df.columns if 'genre' in c), None)
    platform_col  = next((c for c in df.columns if c in ['console', 'platform']), None)
    publisher_col = next((c for c in df.columns if 'publisher' in c), None)
    critic_col    = next((c for c in df.columns if 'critic' in c), None)
    year_col      = next((c for c in df.columns if 'year' in c or 'release' in c), None)

    st.header("2️⃣  Data Cleaning")
    df[sales_col] = pd.to_numeric(df[sales_col], errors='coerce')
    df.dropna(subset=[sales_col], inplace=True)

    if critic_col:
        df[critic_col] = pd.to_numeric(df[critic_col], errors='coerce')
        df[critic_col].fillna(df[critic_col].median(), inplace=True)

    for col in [genre_col, platform_col, publisher_col]:
        if col:
            df[col].fillna('Unknown', inplace=True)

    if year_col:
        try:
            df['year'] = pd.to_datetime(df[year_col], errors='coerce').dt.year
        except:
            df['year'] = pd.to_numeric(df[year_col], errors='coerce')

    df['Sales_Category'] = df[sales_col].apply(sales_category)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Games",       f"{len(df):,}")
    col2.metric("🔴 High Sellers",   f"{(df['Sales_Category']=='High').sum():,}")
    col3.metric("🟡 Medium Sellers", f"{(df['Sales_Category']=='Medium').sum():,}")
    col4.metric("🟢 Low Sellers",    f"{(df['Sales_Category']=='Low').sum():,}")

    st.header("3️⃣  Explore the Data")
    tab1, tab2, tab3 = st.tabs(["🏆 Top Genres", "🕹️ Top Platforms", "📈 Sales Trend"])

    with tab1:
        if genre_col:
            genre_sales = df.groupby(genre_col)[sales_col].sum().sort_values(ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(9, 4))
            sns.barplot(x=genre_sales.values, y=genre_sales.index, palette='viridis', ax=ax)
            ax.set_title('Top 10 Genres by Total Sales')
            ax.set_xlabel('Total Sales (M)')
            st.pyplot(fig); plt.close(fig)
        else:
            st.info("Genre column not found.")

    with tab2:
        if platform_col:
            platform_sales = df.groupby(platform_col)[sales_col].sum().sort_values(ascending=False).head(10)
            fig2, ax2 = plt.subplots(figsize=(9, 4))
            sns.barplot(x=platform_sales.values, y=platform_sales.index, palette='magma', ax=ax2)
            ax2.set_title('Top 10 Platforms by Total Sales')
            ax2.set_xlabel('Total Sales (M)')
            st.pyplot(fig2); plt.close(fig2)
        else:
            st.info("Platform column not found.")

    with tab3:
        if 'year' in df.columns:
            yearly = df.groupby('year')[sales_col].sum().dropna()
            yearly = yearly[(yearly.index >= 1990) & (yearly.index <= 2024)]
            fig3, ax3 = plt.subplots(figsize=(11, 4))
            ax3.plot(yearly.index, yearly.values, marker='o', linewidth=2, color='steelblue')
            ax3.set_title('Global Game Sales Trend')
            ax3.set_xlabel('Year'); ax3.set_ylabel('Total Sales (M)')
            ax3.grid(True, alpha=0.3)
            st.pyplot(fig3); plt.close(fig3)
        else:
            st.info("Year column not found.")

    st.header("4️⃣  Train Model")
    if st.button("🚀 Train Random Forest"):
        df_model     = df.copy()
        encoders     = {}
        unique_vals  = {}
        feature_cols = []

        for col in [genre_col, platform_col, publisher_col]:
            if col and col in df_model.columns:
                le = LabelEncoder()
                df_model[col + '_enc'] = le.fit_transform(df_model[col].astype(str))
                encoders[col]    = le
                unique_vals[col] = sorted(df_model[col].astype(str).unique().tolist())
                feature_cols.append(col + '_enc')

        if critic_col and critic_col in df_model.columns:
            feature_cols.append(critic_col)

        if 'year' in df_model.columns:
            df_model['year'] = df_model['year'].fillna(df_model['year'].median())
            feature_cols.append('year')

        X = df_model[feature_cols]
        y = df_model['Sales_Category']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        with st.spinner("Training…"):
            model = RandomForestClassifier(
                n_estimators=int(n_estimators),
                random_state=42,
                class_weight='balanced'
            )
            model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)

        st.session_state["model"]        = model
        st.session_state["trained"]      = True
        st.session_state["feature_cols"] = feature_cols
        st.session_state["encoders"]     = encoders
        st.session_state["unique_vals"]  = unique_vals
        st.session_state["critic_col"]   = critic_col

        buf = io.BytesIO()
        joblib.dump(model, buf)
        buf.seek(0)
        st.session_state["model_bytes"] = buf.getvalue()

        st.success(f"✅ Model trained! Accuracy: **{acc:.2%}**")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose().round(3))
        with col_b:
            st.subheader("Confusion Matrix")
            labels = ['High', 'Medium', 'Low']
            cm = confusion_matrix(y_test, y_pred, labels=labels)
            fig5, ax5 = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=labels, yticklabels=labels, ax=ax5)
            ax5.set_xlabel("Predicted"); ax5.set_ylabel("Actual")
            st.pyplot(fig5); plt.close(fig5)

        st.subheader("🌟 Feature Importance")
        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
        fig6, ax6 = plt.subplots(figsize=(8, 4))
        importances.plot(kind='barh', ax=ax6, color='steelblue')
        st.pyplot(fig6); plt.close(fig6)

    if st.session_state["model_bytes"] is not None:
        st.download_button("⬇️ Download Trained Model (.pkl)",
                           data=st.session_state["model_bytes"],
                           file_name="gamesales_model.pkl",
                           mime="application/octet-stream")

    st.header("5️⃣  Predict Sales Category")
    if st.session_state["trained"] and st.session_state["model"] is not None:
        st.markdown("Enter a game's details to predict whether it will be a **High / Medium / Low** seller:")

        unique_vals  = st.session_state["unique_vals"]
        encoders     = st.session_state["encoders"]
        feature_cols = st.session_state["feature_cols"]
        critic_col   = st.session_state["critic_col"]
        model        = st.session_state["model"]

        input_data = {}
        cols = st.columns(3)
        i = 0

        for col, label in [(genre_col, 'Genre'), (platform_col, 'Platform'), (publisher_col, 'Publisher')]:
            if col and col in unique_vals:
                with cols[i % 3]:
                    selected = st.selectbox(label, unique_vals[col], key=f"pred_{col}")
                    input_data[col + '_enc'] = encoders[col].transform([selected])[0]
                i += 1

        if critic_col and critic_col in feature_cols:
            with cols[i % 3]:
                input_data[critic_col] = st.slider("Critic Score", 0, 100, 75)
            i += 1

        if 'year' in feature_cols:
            with cols[i % 3]:
                input_data['year'] = st.number_input("Release Year", min_value=1980, max_value=2030, value=2023)

        if st.button("🔮 Predict"):
            input_df   = pd.DataFrame([input_data])[feature_cols]
            prediction = model.predict(input_df)[0]
            proba      = model.predict_proba(input_df)[0]
            proba_dict = dict(zip(model.classes_, proba))

            if prediction == 'High':
                st.success(f"🔴 HIGH seller predicted! (Confidence: {proba_dict.get('High', 0):.1%})")
            elif prediction == 'Medium':
                st.warning(f"🟡 MEDIUM seller predicted! (Confidence: {proba_dict.get('Medium', 0):.1%})")
            else:
                st.info(f"🟢 LOW seller predicted! (Confidence: {proba_dict.get('Low', 0):.1%})")

            prob_df = pd.DataFrame({
                'Category':    list(proba_dict.keys()),
                'Probability': [f"{v:.1%}" for v in proba_dict.values()]
            })
            st.dataframe(prob_df, hide_index=True)
    else:
        st.info("⚠️ Train the model first in Section 4 to unlock predictions.")

else:
    st.info("👆 Upload vgchartz.csv to get started.")