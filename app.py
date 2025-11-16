
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report
import plotly.express as px
import plotly.graph_objects as go

@st.cache_data
def load_data():
    df = pd.read_csv("atelier8_survey_data.csv")
    return df

def main():
    st.set_page_config(
        page_title="ATELIER 8 - Data Intelligence Dashboard",
        layout="wide"
    )

    st.title("ATELIER 8 - Circular Luxury Intelligence Dashboard")
    st.caption("Data-driven insights for restoration, authentication, and circular luxury in the UAE.")

    df = load_data()

    # Sidebar filters
    st.sidebar.header("Filters")
    age_filter = st.sidebar.multiselect(
        "Select Age Group",
        options=sorted(df["age_group"].unique()),
        default=sorted(df["age_group"].unique())
    )
    income_filter = st.sidebar.multiselect(
        "Select Income Level",
        options=sorted(df["income_level"].unique()),
        default=sorted(df["income_level"].unique())
    )
    gender_filter = st.sidebar.multiselect(
        "Select Gender",
        options=sorted(df["gender"].unique()),
        default=sorted(df["gender"].unique())
    )

    filtered_df = df[
        df["age_group"].isin(age_filter) &
        df["income_level"].isin(income_filter) &
        df["gender"].isin(gender_filter)
    ]

    tab_overview, tab_segments, tab_models, tab_upload = st.tabs(
        ["Overview & Story", "Customer Segments (Clustering)", "Predictive Models", "Upload & Score New Data"]
    )

    # ---------------- Overview Tab ----------------
    with tab_overview:
        st.subheader("Business Story: Why ATELIER 8 Matters")
        st.write(
            "ATELIER 8 is a circular luxury restoration and authentication studio focused on extending the life "
            "and value of designer handbags, sneakers, and leather goods. The studio combines artisanal restoration "
            "with digital authentication and curated resale so that UAE luxury consumers can **preserve beauty, "
            "protect asset value, and live more sustainably**."
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Respondents", len(filtered_df))
        with col2:
            early_adopters = (filtered_df["adoption_intent"] >= 4).mean() * 100
            st.metric("% Early Adopters", f"{early_adopters:.1f}%")
        with col3:
            avg_wtp_rest = filtered_df["wtp_restoration_aed"].mean()
            st.metric("Avg WTP - Restoration", f"AED {avg_wtp_rest:,.0f}")
        with col4:
            avg_wtp_auth = filtered_df["wtp_authentication_aed"].mean()
            st.metric("Avg WTP - Authentication", f"AED {avg_wtp_auth:,.0f}")

        st.markdown("---")
        st.subheader("Adoption & Sustainability View")

        col_a, col_b = st.columns(2)
        with col_a:
            # Adoption intent by age
            adoption_age = (
                filtered_df.groupby("age_group")["adoption_intent"]
                .mean()
                .reset_index()
                .sort_values("adoption_intent", ascending=False)
            )
            fig1 = px.bar(
                adoption_age,
                x="age_group",
                y="adoption_intent",
                title="Average Adoption Intention by Age Group",
                labels={"adoption_intent": "Adoption Intention (1–5)", "age_group": "Age Group"}
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col_b:
            # Sustainability importance distribution
            fig2 = px.histogram(
                filtered_df,
                x="sustainability_importance",
                nbins=5,
                title="Sustainability Importance Distribution",
                labels={"sustainability_importance": "Sustainability Importance (1–5)"}
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        st.subheader("Luxury Ownership & Willingness to Pay")

        col_c, col_d = st.columns(2)
        with col_c:
            # Brand ownership
            brand_cols = ["owns_chanel", "owns_lv", "owns_dior", "owns_gucci", "owns_hermes", "owns_sneaker_grails"]
            brand_counts = (
                filtered_df[brand_cols].sum().reset_index()
                .rename(columns={"index": "brand", 0: "count"})
            )
            brand_counts.columns = ["brand", "count"]
            fig3 = px.bar(
                brand_counts,
                x="brand",
                y="count",
                title="Ownership of Key Luxury Brands",
                labels={"brand": "Brand", "count": "Number of Respondents"}
            )
            st.plotly_chart(fig3, use_container_width=True)

        with col_d:
            # Scatter WTP restoration vs income
            fig4 = px.box(
                filtered_df,
                x="income_level",
                y="wtp_restoration_aed",
                title="WTP for Restoration by Income Level",
                labels={"income_level": "Income Level", "wtp_restoration_aed": "WTP Restoration (AED)"}
            )
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown("---")
        st.subheader("WTP & Sustainability Relationship")
        fig5 = px.scatter(
            filtered_df,
            x="sustainability_importance",
            y="wtp_restoration_aed",
            color="income_level",
            title="Sustainability vs WTP for Restoration (Colored by Income)",
            labels={
                "sustainability_importance": "Sustainability Importance (1–5)",
                "wtp_restoration_aed": "WTP Restoration (AED)"
            },
            trendline="ols"
        )
        st.plotly_chart(fig5, use_container_width=True)

    # ---------------- Segmentation (Clustering) Tab ----------------
    with tab_segments:
        st.subheader("Customer Segments using K-Means Clustering")

        st.write(
            "We segment customers based on **willingness to pay, sustainability mindset, ownership patterns, and resale interest** "
            "to design targeted memberships and bundles."
        )

        features = filtered_df[[
            "wtp_restoration_aed",
            "wtp_authentication_aed",
            "sustainability_importance",
            "handbags_owned",
            "sneakers_owned",
            "resale_interest"
        ]].copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(features)

        n_clusters = st.slider("Number of clusters (K)", min_value=2, max_value=6, value=4, step=1)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        filtered_df["cluster"] = clusters

        col1_seg, col2_seg = st.columns([1.3, 1])
        with col1_seg:
            fig_seg = px.scatter(
                filtered_df,
                x="wtp_restoration_aed",
                y="wtp_authentication_aed",
                color="cluster",
                hover_data=["income_level", "age_group", "sustainability_importance", "resale_interest"],
                title="Customer Segments by WTP (Restoration vs Authentication)",
                labels={
                    "wtp_restoration_aed": "WTP Restoration (AED)",
                    "wtp_authentication_aed": "WTP Authentication (AED)",
                    "cluster": "Cluster"
                }
            )
            st.plotly_chart(fig_seg, use_container_width=True)

        with col2_seg:
            cluster_summary = filtered_df.groupby("cluster")[
                ["wtp_restoration_aed", "wtp_authentication_aed", "sustainability_importance",
                 "handbags_owned", "sneakers_owned", "resale_interest"]
            ].mean().round(1)
            st.dataframe(cluster_summary)

        st.markdown("**Interpretation idea:**")
        st.write(
            "- High WTP & high resale interest → potential **Collector / Rotation Enthusiast** membership.\n"
            "- High sneakers & moderate WTP → **Hype Sneaker Owners** with multi-pair cleaning plans.\n"
            "- High sustainability, fewer items → **Conscious Curators** who value long-term care."
        )

    # ---------------- Predictive Models Tab ----------------
    with tab_models:
        st.subheader("Predictive Models: Adoption & Pricing")

        model_tab1, model_tab2, model_tab3 = st.tabs(
            ["Classification: Who Adopts?", "Regression: WTP for Restoration", "Association Patterns"]
        )

        # Classification
        with model_tab1:
            st.markdown("### Classification Model – Who is likely to adopt ATELIER 8?")

            df_clf = filtered_df.copy()
            df_clf["adopt_label"] = (df_clf["adoption_intent"] >= 4).astype(int)

            X = pd.get_dummies(df_clf[[
                "age_group", "income_level", "gender",
                "sustainability_importance", "owns_luxury_items",
                "handbags_owned", "sneakers_owned", "resale_interest"
            ]], drop_first=True)
            y = df_clf["adopt_label"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )

            clf = LogisticRegression(max_iter=1000)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)

            st.write(f"**Accuracy on test data:** {acc:.2f}")

            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose().round(2)
            st.dataframe(report_df)

            st.markdown("**Managerial takeaway:**")
            st.write(
                "Use this model to score leads from campaigns (social media, in-store, referrals) and prioritise "
                "high-probability adopters for premium concierge experiences or targeted bundles."
            )

        # Regression
        with model_tab2:
            st.markdown("### Regression Model – What drives WTP for Restoration?")

            df_reg = filtered_df.copy()
            X_reg = pd.get_dummies(df_reg[[
                "income_level",
                "sustainability_importance",
                "handbags_owned",
                "sneakers_owned",
                "resale_interest"
            ]], drop_first=True)
            y_reg = df_reg["wtp_restoration_aed"]

            reg = LinearRegression()
            reg.fit(X_reg, y_reg)

            coef_df = pd.DataFrame({
                "feature": X_reg.columns,
                "coefficient": reg.coef_
            }).sort_values("coefficient", ascending=False)
            st.write("**Model Coefficients (AED impact per unit change):**")
            st.dataframe(coef_df)

            st.markdown("#### Scenario Simulator")
            col_sim1, col_sim2, col_sim3 = st.columns(3)
            with col_sim1:
                sim_income = st.selectbox("Income level", ["Low", "Mid", "High", "Very High"])
                sim_sust = st.slider("Sustainability importance", 1, 5, 4)
            with col_sim2:
                sim_bags = st.slider("Handbags owned", 0, 10, 2)
                sim_sneakers = st.slider("Sneakers owned", 0, 10, 3)
            with col_sim3:
                sim_resale = st.slider("Resale interest", 1, 5, 4)

            sim_row = pd.DataFrame({
                "income_level": [sim_income],
                "sustainability_importance": [sim_sust],
                "handbags_owned": [sim_bags],
                "sneakers_owned": [sim_sneakers],
                "resale_interest": [sim_resale]
            })
            sim_row_enc = pd.get_dummies(sim_row, columns=["income_level"], drop_first=True)
            sim_row_enc = sim_row_enc.reindex(columns=X_reg.columns, fill_value=0)

            pred_wtp = reg.predict(sim_row_enc)[0]
            st.success(f"Estimated WTP for restoration: **AED {pred_wtp:,.0f}**")

            st.markdown("**Managerial takeaway:**")
            st.write(
                "Use this simulator to design pricing bands and membership benefits grounded in real data, "
                "avoiding underpricing complex jobs or overpricing entry-level services."
            )

        # Association patterns
        with model_tab3:
            st.markdown("### Association Insights – What services and brands co-occur?")
            st.write(
                "Instead of a full Apriori implementation, we compute simple co-occurrence patterns between luxury brands. "
                "This still helps design bundles and follow-up offers."
            )

            brand_cols = ["owns_chanel", "owns_lv", "owns_dior", "owns_gucci", "owns_hermes", "owns_sneaker_grails"]
            brand_data = filtered_df[brand_cols]

            total_customers = len(brand_data)
            pairs = []
            for i, col_i in enumerate(brand_cols):
                for j, col_j in enumerate(brand_cols):
                    if i >= j:
                        continue
                    both = ((brand_data[col_i] == 1) & (brand_data[col_j] == 1)).sum()
                    support = both / total_customers
                    if support == 0:
                        continue
                    conf_i_j = both / (brand_data[col_i] == 1).sum() if (brand_data[col_i] == 1).sum() > 0 else 0
                    conf_j_i = both / (brand_data[col_j] == 1).sum() if (brand_data[col_j] == 1).sum() > 0 else 0
                    pairs.append({
                        "rule": f"{col_i} -> {col_j}",
                        "support": round(support, 3),
                        "confidence": round(conf_i_j, 3)
                    })
                    pairs.append({
                        "rule": f"{col_j} -> {col_i}",
                        "support": round(support, 3),
                        "confidence": round(conf_j_i, 3)
                    })

            assoc_df = pd.DataFrame(pairs).sort_values("confidence", ascending=False).head(10)
            st.write("**Top Association-like Patterns (Brand Ownership):**")
            st.dataframe(assoc_df)

            st.markdown("**How to use this:**")
            st.write(
                "- If `owns_chanel -> owns_lv` has high confidence, you can proactively suggest LV-friendly care plans "
                "to Chanel clients.\n"
                "- Bundle authentication or spa packages around the most common brand combinations."
            )

    # ---------------- Upload & Score Tab ----------------
    with tab_upload:
        st.subheader("Upload Your Own Data & Score Adoption Probability")

        st.write(
            "Upload a CSV with the **same column structure** as the sample dataset to score new leads "
            "and simulate their adoption probability for ATELIER 8 services."
        )

        uploaded = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded is not None:
            user_df = pd.read_csv(uploaded)
            st.write("Preview of uploaded data:")
            st.dataframe(user_df.head())

            try:
                df_clf = df.copy()
                df_clf["adopt_label"] = (df_clf["adoption_intent"] >= 4).astype(int)
                X_base = pd.get_dummies(df_clf[[
                    "age_group", "income_level", "gender",
                    "sustainability_importance", "owns_luxury_items",
                    "handbags_owned", "sneakers_owned", "resale_interest"
                ]], drop_first=True)
                y_base = df_clf["adopt_label"]

                clf_full = LogisticRegression(max_iter=1000)
                clf_full.fit(X_base, y_base)

                X_user = pd.get_dummies(user_df[[
                    "age_group", "income_level", "gender",
                    "sustainability_importance", "owns_luxury_items",
                    "handbags_owned", "sneakers_owned", "resale_interest"
                ]], drop_first=True)

                # align columns
                X_user = X_user.reindex(columns=X_base.columns, fill_value=0)
                probs = clf_full.predict_proba(X_user)[:, 1]

                user_df["adoption_probability"] = np.round(probs, 3)
                st.success("Scored adoption probabilities for uploaded leads.")
                st.dataframe(user_df.head())

                csv = user_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Scored Data as CSV",
                    data=csv,
                    file_name="atelier8_scored_leads.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error while scoring data: {e}")

    st.markdown("---")
    st.caption("ATELIER 8 · Circular Luxury · Data-Driven Stewardship")

if __name__ == "__main__":
    main()
