"""City Hotel results dashboard and saved-model booking predictions."""

import base64
import hashlib
import json
import math
import sys
import traceback
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs"
REG = OUT / "regression_m2"
CLS = OUT / "classification_m2_youssef_20261206"
CLU = OUT / "clustering_m2/final_20261209"

BLUE = "#2F6FA8"
TEAL = "#14A3A3"

NAMES = {
    "linear": "Linear Regression",
    "logistic": "Logistic Regression",
    "forest": "Random Forest",
    "boost": "Histogram Gradient Boosting",
}
REDUCERS = ("pca", "lda")
VIEWS = ["Baseline vs tuned", "Dimensionality reduction", "All experiments"]

PERIOD_START = date(2015, 7, 1)
PERIOD_END = date(2017, 8, 31)

FIELD_LABELS = {
    "LeadTime": "Lead time",
    "ArrivalDateYear": "Arrival year",
    "ArrivalDateMonth": "Arrival month",
    "ArrivalDateWeekNumber": "Arrival week number",
    "ArrivalDateDayOfMonth": "Arrival day of month",
    "Adults": "Adults",
    "Children": "Children",
    "Babies": "Babies",
    "Meal": "Meal code",
    "MarketSegment": "Market segment",
    "DistributionChannel": "Distribution channel",
    "IsRepeatedGuest": "Returning guest",
    "PreviousCancellations": "Previous cancellations",
    "PreviousBookingsNotCanceled": "Previous noncanceled bookings",
    "ReservedRoomType": "Reserved room code",
    "CustomerType": "Customer type",
}


# --------------------------------------------------------------------------
# Safe file access
# --------------------------------------------------------------------------


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def file_stamp(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {rel(path)}")
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_json(path):
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{rel(path)} is not valid JSON ({exc.msg}).") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{rel(path)} does not contain a JSON object.")
    return data


@st.cache_data(show_spinner=False)
def _json_cached(path_str, mtime_ns, size):
    return parse_json(Path(path_str))


def read_json(path):
    mtime_ns, size = file_stamp(path)
    return _json_cached(str(path), mtime_ns, size)


@st.cache_data(show_spinner=False)
def _csv_cached(path_str, mtime_ns, size):
    try:
        frame = pd.read_csv(path_str)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"{rel(path_str)} is not a readable CSV file.") from exc
    if frame.empty:
        raise ValueError(f"{rel(path_str)} contains no rows.")
    return frame


def read_csv(path, required=()):
    mtime_ns, size = file_stamp(path)
    frame = _csv_cached(str(path), mtime_ns, size).copy()
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{rel(path)} is missing columns: {', '.join(missing)}."
        )
    return frame


def get(record, *keys, source="Saved record"):
    value = record
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"{source} is missing field '{'.'.join(keys)}'.")
        value = value[key]
    return value


def number(record, *keys, source="Saved record"):
    value = get(record, *keys, source=source)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{source} field '{'.'.join(keys)}' is not a finite number."
        )
    return float(value)


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------


def show_error(message, exc):
    if isinstance(exc, FileNotFoundError):
        st.error(f"{message} {exc}")
    else:
        st.error(message)
    with st.expander("Diagnostic details"):
        st.code(
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        )


@contextmanager
def guard(message):
    """Show a concise error instead of crashing the page."""
    try:
        yield
    except Exception as exc:  # Streamlit control-flow exceptions are not caught
        show_error(message, exc)


def label(value):
    value = str(value)
    if "_" not in value:
        return NAMES.get(value, value)
    family, stage = value.split("_", 1)
    stage = stage.upper() if stage in REDUCERS else stage.title()
    return f"{NAMES.get(family, family)} | {stage}"


def family_of(candidate):
    return str(candidate).split("_", 1)[0]


def stage_of(candidate):
    candidate = str(candidate)
    return candidate.split("_", 1)[1] if "_" in candidate else ""


def table(frame):
    st.dataframe(
        frame.style.format(precision=4),
        hide_index=True,
        width="stretch",
    )


def figure(path, caption, width=760):
    from PIL import Image
    file_stamp(path)
    with Image.open(path) as image:
        native_width, native_height = image.size
    scale = min(1.0, width / native_width, 450 / native_height)
    display_width = max(1, int(native_width * scale))
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.image(str(path), caption=caption, width=display_width)


def metric_row(record, fields, source):
    values = [
        (title, number(record, key, source=source)) for key, title in fields
    ]
    for column, (title, value) in zip(st.columns(len(values)), values):
        column.metric(title, f"{value:.4f}")


def frozen_label(directory):
    freeze = read_json(directory / "freeze.json")
    return label(get(freeze, "candidate", source=f"{rel(directory)}/freeze.json"))


def split_counts():
    counts = get(
        read_json(OUT / "data/split_metadata.json"),
        "row_counts",
        source="split_metadata.json",
    )
    parsed = {}
    for key in ("train", "validation", "test"):
        value = counts.get(key) if isinstance(counts, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"split_metadata.json row_counts.{key} is invalid.")
        parsed[key] = value
    return parsed


def test_count_or_none():
    try:
        return split_counts()["test"]
    except Exception:
        return None


# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------


def overview():
    st.markdown('<h2 class="overview-title">Overview</h2>', unsafe_allow_html=True)
    with guard("Split counts could not be loaded."):
        counts = split_counts()
        for column, title, value in zip(
            st.columns(4), ["Bookings", "Training", "Validation", "Test"],
            [sum(counts.values()), counts["train"], counts["validation"], counts["test"]],
        ):
            column.metric(title, f"{value:,}")

    st.write("")
    columns = st.columns(3)
    with columns[0]:
        with guard("Regression summary unavailable."):
            record = read_json(REG / "final_test.json")
            mae = number(record, "metrics", "mae", source="Regression final test")
            r2 = number(record, "metrics", "r2", source="Regression final test")
            st.markdown(f"""<section class="result-card regression-card">
                <div class="task-label">REGRESSION</div>
                <h3>Recorded ADR</h3><p class="model-label">Random Forest</p>
                <div class="score-pair">
                    <div><span>Test MAE</span><strong>{mae:.4f}</strong></div>
                    <div><span>Test R²</span><strong>{r2:.4f}</strong></div>
                </div><p class="card-foot">Held-out test bookings</p>
                </section>""", unsafe_allow_html=True)
    with columns[1]:
        with guard("Classification summary unavailable."):
            record = read_json(CLS / "final_test.json")
            f1 = number(record, "metrics", "f1", source="Classification final test")
            auc = number(record, "metrics", "roc_auc", source="Classification final test")
            threshold = number(record, "decision_threshold", source="Classification final test")
            st.markdown(f"""<section class="result-card classification-card">
                <div class="task-label">CLASSIFICATION</div>
                <h3>Cancellation</h3><p class="model-label">Random Forest</p>
                <div class="score-pair">
                    <div><span>Test F1</span><strong>{f1:.4f}</strong></div>
                    <div><span>Test ROC-AUC</span><strong>{auc:.4f}</strong></div>
                </div><p class="card-foot">Held-out test · Threshold {threshold:.2f}</p>
                </section>""", unsafe_allow_html=True)
    with columns[2]:
        with guard("Clustering summary unavailable."):
            winner = get(read_json(CLU / "selection.json"), "analysis_winner", source="Clustering selection")
            silhouette = number(winner, "metrics", "silhouette", source="Clustering selection")
            db = number(winner, "metrics", "davies_bouldin", source="Clustering selection")
            st.markdown(f"""<section class="result-card clustering-card">
                <div class="task-label">CLUSTERING</div>
                <h3>Booking Groups</h3><p class="model-label">Agglomerative · 3 clusters</p>
                <div class="score-pair">
                    <div><span>Silhouette</span><strong>{silhouette:.4f}</strong></div>
                    <div><span>Davies–Bouldin</span><strong>{db:.4f}</strong></div>
                </div><p class="card-foot">Training comparison sample · 5,000 bookings</p>
                </section>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data Analysis
# --------------------------------------------------------------------------


def analysis():
    st.markdown('<h2 style="text-align:center;">Data Analysis</h2>', unsafe_allow_html=True)

    figures = {
        "Cancellation Balance": "cancellation_balance.png",
        "ADR Distribution": "adr_distribution.png",
        "Monthly Arrivals": "arrivals_by_month.png",
        "Missing Values": "missing_values.png",
        "Market Segments": "cancellation_by_market_segment.png",
        "Lead Time and Stay": "lead_time_and_stay_length.png",
        "Reserved Rooms": "adr_by_reserved_room.png",
    }

    chosen = st.selectbox("Visualization", list(figures))
    with guard("This figure could not be displayed."):
        figure(OUT / "eda/figures" / figures[chosen], chosen)

    if chosen == "ADR Distribution":
        st.caption("Zoomed distribution; extreme records remain in the data.")
    elif chosen == "Monthly Arrivals":
        st.caption("The first and last years are partial.")

    with st.expander("Explore summary tables"):
        with guard("Summary tables could not be loaded."):
            summaries = {
                "Cancellation Balance": ("cancellation_balance.csv", "Counts and fractions of canceled and noncanceled source bookings."),
                "Missing Values and Categories": ("missingness_and_cardinality.csv", "Missing, not-applicable and distinct-value counts for all 31 source fields."),
                "Numeric Summary": ("numeric_summary.csv", "Recorded numerical ranges, percentiles and skewness."),
                "Monthly Arrivals": ("arrivals_by_month.csv", "Monthly booking counts, median ADR and cancellation fractions; edge years are partial."),
                "Market Segments": ("market_segment_summary.csv", "Observed counts, median ADR and cancellation fractions by market segment."),
                "Highest Recorded ADR Examples": ("adr_extreme_examples.csv", "The 15 highest recorded ADR values. Row ID is the zero-based source position, not a model input."),
                "Unusual Record Summary": ("review_flag_summary.csv", "Review flags can overlap. These records were investigated, not automatically deleted."),
            }
            selected = st.selectbox("Summary", list(summaries), key="eda_summary")
            filename, description = summaries[selected]
            st.caption(description)
            table(read_csv(OUT / "eda/tables" / filename))
            st.caption("Full-source descriptive evidence from H2.csv; not prediction or final-test performance.")


# --------------------------------------------------------------------------
# Regression and classification
# --------------------------------------------------------------------------


def select_view(frame, view):
    stages = frame["candidate"].map(stage_of)
    families = frame["candidate"].map(family_of)
    if view == VIEWS[0]:
        mask = ~stages.isin(REDUCERS)
    elif view == VIEWS[1]:
        reduced_families = set(families[stages.isin(REDUCERS)])
        mask = stages.isin(REDUCERS) | (
            stages.eq("baseline") & families.isin(reduced_families)
        )
    else:
        mask = pd.Series(True, index=frame.index)
    return frame.loc[mask]


def search_details(directory, candidates):
    with st.expander("Search and dimensionality reduction"):
        with guard("Search details could not be loaded."):
            candidate = st.selectbox(
                "Experiment",
                candidates,
                format_func=label,
                key=f"search_{directory.name}",
            )
            source = f"{candidate}_cv.json"
            record = read_json(directory / source)

            st.caption(
                f"Configurations: {get(record, 'candidate_count', source=source)} | "
                f"CV fits: {get(record, 'cv_fit_count', source=source)} | "
                f"Scorer: {get(record, 'scoring', source=source)}"
            )

            space = get(record, "search_space", source=source)
            best = get(record, "best_parameters", source=source)
            if space:
                rows = [
                    {
                        "Parameter": key.replace("model__", "").replace(
                            "reduce__", "reducer: "
                        ),
                        "Tested": json.dumps(values),
                        "Selected": json.dumps(best.get(key)),
                    }
                    for key, values in space.items()
                ]
                table(pd.DataFrame(rows))
            else:
                st.caption("Fixed configuration; no parameter search.")

            table(
                pd.DataFrame(
                    [
                        {
                            "Property": key.replace("_", " ").title(),
                            "Value": json.dumps(value),
                        }
                        for key, value in get(
                            record, "representation", source=source
                        ).items()
                    ]
                )
            )


def development_tab(is_reg, directory, comparison):
    view = st.radio(
        "Experiments",
        VIEWS,
        horizontal=True,
        key=f"view_{directory.name}",
    )
    visible = select_view(comparison, view)

    if visible.empty:
        st.info("No saved experiments match this view.")
    else:
        fields = ["cv_mae", "mae"] if is_reg else ["f1", "selected_f1"]
        headings = (
            ["Training CV MAE", "Validation MAE"]
            if is_reg
            else [
                "Validation F1 at default 0.50",
                "Validation F1 at selected threshold",
            ]
        )
        chart = visible.set_index("candidate")[fields].rename(
            columns=dict(zip(fields, headings))
        )
        chart.index = chart.index.map(label)

        st.bar_chart(
            chart,
            horizontal=True,
            stack=False,
            sort=False,
            height=max(260, 80 + 52 * len(chart)),
            color=[BLUE, TEAL],
        )
        st.caption(
            "Development results, not final test results. "
            + (
                "Lower MAE is better; bars are separate measurements."
                if is_reg
                else "Higher F1 is better; each candidate has its own "
                "validation-selected threshold."
            )
        )
        if view == VIEWS[1]:
            st.caption(
                "Original-feature baselines use the same estimator settings "
                "as the PCA/LDA experiments for a controlled comparison."
            )

    with st.expander("Comparison table"):
        fields = (
            ["candidate", "cv_mae", "mae", "rmse", "r2"]
            if is_reg
            else [
                "candidate",
                "cv_f1",
                "f1",
                "selected_threshold",
                "selected_f1",
                "roc_auc",
                "average_precision",
            ]
        )
        if "fit_seconds" in comparison.columns:
            fields.append("fit_seconds")
        shown = comparison[fields].copy()
        shown["candidate"] = shown["candidate"].map(label)
        shown = shown.rename(
            columns={
                "candidate": "Experiment",
                "cv_mae": "Training CV MAE",
                "mae": "Validation MAE",
                "rmse": "Validation RMSE",
                "r2": "Validation R²",
                "fit_seconds": "Refit seconds",
                "cv_f1": "Training CV F1",
                "f1": "Validation F1 at default 0.50",
                "selected_threshold": "Selected threshold",
                "selected_f1": "Validation F1 at selected threshold",
                "roc_auc": "Validation ROC-AUC",
                "average_precision": "Validation average precision",
            }
        )
        table(shown)

    search_details(directory, comparison["candidate"].tolist())

    with st.expander("Interpretation"):
        if is_reg:
            best = comparison.loc[comparison["mae"].idxmin(), "candidate"]
            st.write(
                f"{label(best)} has the lowest validation MAE. "
                "A validation ADR of 5,400 strongly affects RMSE. "
                "PCA increased linear-model MAE."
            )
        else:
            freeze = read_json(directory / "freeze.json")
            st.write(
                f"{frozen_label(directory)} was frozen at threshold "
                f"{number(freeze, 'threshold', source='classification freeze.json'):.2f}. "
                "Recall rises with more false alarms. The default-threshold "
                "CV/validation gap remains a limitation. "
                "AP means average precision, not PR-AUC."
            )


def confusion_matrix_view(matrix, test_total):
    valid = (
        isinstance(matrix, list)
        and len(matrix) == 2
        and all(isinstance(row, list) and len(row) == 2 for row in matrix)
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for row in matrix
            for value in row
        )
    )
    if not valid:
        raise ValueError("Saved confusion matrix is not a 2×2 table of counts.")

    total = sum(sum(row) for row in matrix)
    if test_total is not None and total != test_total:
        st.warning(
            f"Confusion matrix total ({total:,}) differs from the saved "
            f"test split ({test_total:,})."
        )

    rows = ["Actual: not canceled (0)", "Actual: canceled (1)"]
    cols = ["Predicted: not canceled (0)", "Predicted: canceled (1)"]
    frame = pd.DataFrame(matrix, index=rows, columns=cols)

    try:
        import altair as alt

        long = pd.DataFrame(
            [
                {"Actual": rows[i], "Predicted": cols[j], "Bookings": matrix[i][j]}
                for i in range(2)
                for j in range(2)
            ]
        )
        base = alt.Chart(long).encode(
            x=alt.X(
                "Predicted:N",
                sort=cols,
                title=None,
                axis=alt.Axis(labelAngle=0, orient="top"),
            ),
            y=alt.Y("Actual:N", sort=rows, title=None),
        )
        heat = base.mark_rect().encode(
            color=alt.Color(
                "Bookings:Q",
                scale=alt.Scale(range=["#E6F2F4", "#7FC4CE"]),
                legend=None,
            )
        )
        text = base.mark_text(fontSize=16, color="#0F2A3D").encode(
            text=alt.Text("Bookings:Q", format=",")
        )
        st.altair_chart((heat + text).properties(height=230), width="stretch")
    except ImportError:
        st.table(frame)

    st.caption("Rows are actual outcomes; columns are predicted outcomes.")


def final_tab(is_reg, directory):
    source = f"{rel(directory)}/final_test.json"
    record = read_json(directory / "final_test.json")
    test_total = test_count_or_none()
    count_text = f" | {test_total:,} held-out test bookings" if test_total else ""
    st.caption(f"Frozen {frozen_label(directory)} | Training-only fit{count_text}")

    if is_reg:
        metric_row(
            get(record, "metrics", source=source),
            [("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")],
            source,
        )
        st.caption(
            "MAE and RMSE use recorded ADR units; R² is dimensionless. "
            "Validation and test contain different bookings."
        )
        return

    metrics = get(record, "metrics", source=source)
    metric_row(
        metrics,
        [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
        ],
        source,
    )
    metric_row(
        metrics,
        [
            ("f1", "F1 at frozen threshold"),
            ("roc_auc", "ROC-AUC"),
            ("average_precision", "Average precision"),
        ],
        source,
    )
    st.caption(
        f"Positive class 1 = canceled. Frozen decision threshold: "
        f"{number(record, 'decision_threshold', source=source):.2f}. "
        "Average precision is not labeled PR-AUC."
    )
    confusion_matrix_view(get(record, "confusion_matrix", source=source), test_total)


def supervised(task):
    is_reg = task == "Regression"
    directory = REG if is_reg else CLS

    st.header(task)
    st.caption(
        "Target: recorded Average Daily Rate (ADR)"
        if is_reg
        else "Target: cancellation (positive class 1 = canceled)"
    )

    required = (
        ["candidate", "cv_mae", "mae", "rmse", "r2"]
        if is_reg
        else [
            "candidate",
            "cv_f1",
            "f1",
            "selected_threshold",
            "selected_f1",
            "roc_auc",
            "average_precision",
        ]
    )
    comparison = None
    with guard("Saved model comparison could not be loaded."):
        comparison = read_csv(directory / "comparison.csv", required)

    development, final = st.tabs(["Model Comparison", "Final Test"])

    with development:
        if comparison is None:
            st.info("Comparison results are unavailable.")
        else:
            with guard("The comparison view could not be rendered."):
                development_tab(is_reg, directory, comparison)

    with final:
        with guard("Final test results could not be loaded."):
            final_tab(is_reg, directory)


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------


def algorithm_comparison():
    rep = st.selectbox(
        "Representation",
        ["bounded3", "shared"],
        format_func=lambda value: (
            "Bounded Numeric" if value == "bounded3" else "Original Shared"
        ),
    )

    columns = [
        "representation",
        "algorithm",
        "stage",
        "parameters",
        "silhouette",
        "davies_bouldin",
        "eligible",
        "stability_mean_ari",
    ]
    frame = read_csv(CLU / "comparison.csv", columns)
    summary_rows = len(frame)
    total_settings = len(get(read_json(CLU / "results.json"), "trials", source="Clustering results.json"))
    frame = frame.loc[frame["representation"].eq(rep)].copy()

    if frame.empty:
        st.info("No saved settings for this representation.")
    else:
        eligible = (
            frame["eligible"].astype(str).str.lower().isin(["true", "1", "1.0"])
        )
        best = (
            frame.loc[eligible]
            .sort_values("silhouette", ascending=False)
            .drop_duplicates(["algorithm", "stage"])
        )
        if best.empty:
            st.info("No eligible settings for this representation.")
        else:
            chart = best.assign(
                Setting=best["algorithm"].astype(str)
                + " | "
                + best["stage"].astype(str)
            ).set_index("Setting")[["silhouette"]]
            chart = chart.rename(columns={"silhouette": "Comparison silhouette"})
            st.bar_chart(
                chart,
                horizontal=True,
                sort=False,
                height=max(220, 80 + 50 * len(chart)),
                color=BLUE,
            )
            st.caption(
                "Best eligible setting per algorithm and stage, comparison "
                "sample. Higher silhouette is better; Davies–Bouldin (lower "
                "is better) is in the table."
            )

        with st.expander("Scores and settings"):
            table(
                frame[columns[1:]].rename(
                    columns={
                        "algorithm": "Algorithm",
                        "stage": "Stage",
                        "parameters": "Settings",
                        "silhouette": "Silhouette",
                        "davies_bouldin": "Davies–Bouldin",
                        "eligible": "Eligible",
                        "stability_mean_ari": "Stability ARI",
                    }
                )
            )

        with guard("The comparison figure could not be displayed."):
            figure(
                CLU / f"{rep}_comparison_pca.png",
                "Same 5,000 training bookings. PCA is for display only.",
                width=1000,
            )

    st.caption(
        f"{total_settings} searched settings; {summary_rows} baseline/optimized summary rows across two representations. "
        "bounded3 limits standardized numeric outputs to [-3, 3]."
    )

    with st.expander("Selection notes"):
        st.write(
            "Shared K-Means and hierarchy had no eligible optimized "
            "candidate. Bounded hierarchy selected the same setting "
            "as its baseline."
        )
        st.write(
            "Stability methods differ between hierarchy and "
            "native-predict models. Scores across representations "
            "describe different geometries."
        )


def booking_groups():
    results = read_json(CLU / "results.json")
    metrics = get(results, "final_assignment", "metrics", source="Clustering results.json")
    metric_row(
        metrics,
        [("silhouette", "Sampled silhouette"), ("davies_bouldin", "Davies–Bouldin")],
        "Clustering results.json",
    )
    st.caption(
        "Saved K-Means fitted on 55,532 training bookings; these scores are "
        "separate from the comparison-sample scores."
    )

    profiles = read_csv(
        CLU / "full_bounded3_kmeans_profiles.csv", ["cluster", "size"]
    )
    sizes = profiles[["cluster", "size"]].copy()
    sizes["cluster"] = sizes["cluster"].map(lambda value: f"Cluster {value}")
    st.bar_chart(sizes.set_index("cluster")["size"], height=260, color=TEAL)

    with st.expander("Group profiles"):
        table(profiles)

    with guard("The cluster figure could not be displayed."):
        figure(
            CLU / "final_clusters.png",
            "Saved training assignments. Cluster IDs are arbitrary.",
        )


def clustering():
    st.header("Clustering")

    left, right = st.columns(2)
    left.info("Analysis winner: Agglomerative / Ward / 3 clusters")
    right.info("Saved assignment model: K-Means / 2 clusters")

    comparison, groups = st.tabs(["Algorithm Comparison", "Booking Groups"])

    with comparison:
        with guard("Algorithm comparison could not be loaded."):
            algorithm_comparison()

    with groups:
        with guard("Booking-group results could not be loaded."):
            booking_groups()

    st.caption(
        "Training only. Membership inherits the outcome-informed M1 split. "
        "Cluster IDs are descriptive, not validated business segments."
    )


# --------------------------------------------------------------------------
# Saved-model inference
# --------------------------------------------------------------------------


def model_location(task):
    if task == "regression":
        return REG, "regression.joblib"
    return CLS, "classification.joblib"


def bundle_signature(directory, filename):
    freeze = parse_json(directory / "freeze.json")
    candidate = get(freeze, "candidate", source=f"{rel(directory)}/freeze.json")
    paths = [
        directory / filename,
        directory / "freeze.json",
        directory / f"{candidate}_validation.json",
        ROOT / "config.yaml",
    ]
    for path in paths:
        file_stamp(path)
    return tuple(sha256_file(path) for path in paths)


@st.cache_resource(show_spinner=False)
def load_model(task, signature):
    """Load a trusted saved pipeline. `signature` holds file hashes so that
    any changed model, freeze, validation record, or config reloads it."""
    from src.classification.milestone2 import checksum, load_classification
    from src.features.policy import get_features
    from src.regression.milestone2 import load_regression
    from src.settings import load_config

    config = load_config(ROOT / "config.yaml")
    directory = model_location(task)[0]
    freeze = parse_json(directory / "freeze.json")
    record_path = directory / f"{freeze['candidate']}_validation.json"
    record = parse_json(record_path)

    if freeze["features"] != get_features(task, config):
        raise ValueError("Saved model features differ from the active policy.")

    for key in ("split_version", "feature_policy_version"):
        if record[key] != config["decisions"][key]:
            raise ValueError(f"Saved model {key} differs from configuration.")

    if task == "classification":
        if checksum(ROOT / "config.yaml") != freeze["config_sha256"]:
            raise ValueError("Configuration differs from the frozen classifier.")
        model, freeze = load_classification(directory)
    else:
        if sha256_file(record_path) != freeze["validation_record_sha256"]:
            raise ValueError(
                "Regression validation evidence differs from its freeze record."
            )
        model = load_regression(directory)

    return model, freeze, config


def check_regression(raw):
    if raw is None or isinstance(raw, bool):
        raise ValueError("Regression output is not a number.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Regression output is not a number.") from exc
    if not math.isfinite(value):
        raise ValueError("Regression output is not finite.")
    return value


def check_classification(raw, expected_threshold):
    if not isinstance(raw, dict):
        raise ValueError("Classification output is not a mapping.")
    for key in ("is_canceled", "cancellation_probability", "decision_threshold"):
        if key not in raw:
            raise ValueError(f"Classification output is missing '{key}'.")

    try:
        probability = float(raw["cancellation_probability"])
        threshold = float(raw["decision_threshold"])
        expected = float(expected_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Classification output contains non-numeric values.") from exc

    if not all(math.isfinite(v) for v in (probability, threshold, expected)):
        raise ValueError("Classification output contains nonfinite values.")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Cancellation probability is outside [0, 1].")
    if abs(threshold - expected) > 1e-12:
        raise ValueError("Returned threshold differs from the frozen threshold.")

    predicted = raw["is_canceled"]
    if isinstance(predicted, bool):
        predicted = int(predicted)
    if predicted not in (0, 1):
        raise ValueError("Predicted label is not binary.")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Decision threshold is outside [0, 1].")
    if predicted != int(probability >= threshold):
        raise ValueError("Predicted label is inconsistent with the threshold.")

    return {
        "is_canceled": int(predicted),
        "cancellation_probability": probability,
        "decision_threshold": threshold,
    }


def predict_one(task, booking):
    from src.classification.milestone2 import predict_booking as classify
    from src.regression.milestone2 import predict_booking as regress

    directory, filename = model_location(task)
    model, freeze, config = load_model(
        task, bundle_signature(directory, filename)
    )

    # Fresh copy per call: nothing is cached for predictions or inputs.
    with threadpool_limits(limits=1):
        if task == "regression":
            return check_regression(regress(model, dict(booking), config))
        raw = classify(model, dict(booking), config, freeze["threshold"])
        return check_classification(raw, freeze["threshold"])


def friendly_message(exc):
    if isinstance(exc, FileNotFoundError):
        return f"A required saved file is missing. {exc}"
    if isinstance(exc, ImportError):
        return "Project code needed by this model could not be imported."
    if isinstance(exc, ValueError):
        return (
            "An integrity, consistency, or output check failed. "
            "The saved model was not used."
        )
    return (
        "The saved model bundle could not be loaded or run; it may be "
        "corrupt or incompatible."
    )


def run_submission(booking, input_error_type):
    outcome = {"input_errors": None, "regression": None, "classification": None}
    try:
        from src.data.booking_input import validate_booking_input
        from src.settings import load_config
        config = load_config(ROOT / "config.yaml")
        for task in ("regression", "classification"):
            validate_booking_input(task, booking, config=config)
    except input_error_type as exc:
        outcome["input_errors"] = dict(
            getattr(exc, "field_errors", None) or {"input": str(exc)}
        )
        return outcome
    except Exception as exc:
        for task in ("regression", "classification"):
            outcome[task] = {
                "ok": False,
                "message": "Booking validation is unavailable. Check configuration and project code.",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        return outcome
    for task in ("regression", "classification"):
        try:
            outcome[task] = {"ok": True, "value": predict_one(task, booking)}
        except input_error_type as exc:
            errors = getattr(exc, "field_errors", None) or {"input": str(exc)}
            outcome["input_errors"] = dict(errors)
            outcome["regression"] = outcome["classification"] = None
            break
        except Exception as exc:
            outcome[task] = {
                "ok": False,
                "message": friendly_message(exc),
                "detail": f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}",
            }
    return outcome


def summary_line(booking):
    children = "unknown" if booking["Children"] is None else booking["Children"]
    return (
        f"Arrival {booking['ArrivalDateMonth']} {booking['ArrivalDateDayOfMonth']}, "
        f"{booking['ArrivalDateYear']} · lead time {booking['LeadTime']} days · "
        f"{booking['Adults']} adults · children {children} · "
        f"{booking['MarketSegment']} / {booking['CustomerType']}"
    )


def render_prediction(state):
    booking = state["booking"]
    outcome = state["outcome"]

    st.subheader("Results for the submitted booking")
    st.caption(f"Submission #{state['count']} · {summary_line(booking)}")
    st.caption(
        "Results do not change until the form is submitted again."
    )

    with st.expander("Submitted values"):
        table(
            pd.DataFrame(
                {
                    "Field": [FIELD_LABELS[key] for key in FIELD_LABELS],
                    "Value": [
                        "Unknown"
                        if booking[key] is None
                        else str(booking[key])
                        for key in FIELD_LABELS
                    ],
                }
            )
        )

    for note in state["notes"]:
        st.warning(note)

    if outcome["input_errors"]:
        st.error("The booking was not accepted. Fix these fields and submit again.")
        for field, message in outcome["input_errors"].items():
            name = FIELD_LABELS.get(field)
            heading = f"{name} (`{field}`)" if name else f"`{field}`"
            st.markdown(f"- **{heading}**: {message}")
        return

    left, right = st.columns(2)
    for task, column in (("regression", left), ("classification", right)):
        result = outcome[task]
        with column, st.container(border=True):
            if result is None:
                st.info("No result.")
            elif not result["ok"]:
                st.subheader(
                    "Recorded ADR Estimate"
                    if task == "regression"
                    else "Cancellation Estimate"
                )
                st.error(result["message"])
                with st.expander("Diagnostic details"):
                    st.code(result["detail"])
            elif task == "regression":
                st.subheader("Recorded ADR Estimate")
                st.metric("Predicted ADR", f"{result['value']:.2f}")
                st.caption("Recorded rate units; not a pricing recommendation.")
            else:
                value = result["value"]
                st.subheader("Cancellation Estimate")
                st.metric(
                    "Cancellation probability",
                    f"{value['cancellation_probability']:.1%}",
                )
                st.write(
                    "Predicted label: "
                    + ("Canceled (1)" if value["is_canceled"] else "Not canceled (0)")
                )
                st.caption(
                    f"Frozen decision threshold: {value['decision_threshold']:.2f}. "
                    "A model estimate, not a guaranteed outcome."
                )


def model_status():
    rows = []
    for task in ("regression", "classification"):
        directory, filename = model_location(task)
        names = [directory / filename, directory / "freeze.json"]
        try:
            candidate = parse_json(directory / "freeze.json")["candidate"]
            names.append(directory / f"{candidate}_validation.json")
        except Exception:
            pass
        names.append(ROOT / "config.yaml")
        for path in names:
            rows.append(
                {
                    "Model": task.title(),
                    "File": rel(path),
                    "Status": "Found" if path.is_file() else "Missing",
                }
            )
    table(pd.DataFrame(rows))
    if st.button("Reload saved models", key="reload_models"):
        load_model.clear()
        st.toast("Model cache cleared; models reload on the next submission.")


def prediction():
    st.markdown('<h2 style="text-align:center;color:#ef4444;">Booking Prediction</h2>', unsafe_allow_html=True)
    st.caption(
        "Enter booking details known at entry. Saved Random Forest "
        "pipelines calculate fresh predictions; nothing is retrained."
    )

    try:
        from src.data.booking_input import BookingInputError
        from src.data.schema import MONTHS
    except Exception as exc:
        show_error(
            "Booking prediction is unavailable: the shared validator "
            "could not be imported.",
            exc,
        )
        return

    with st.expander("Saved model files"):
        with guard("Model file status could not be checked."):
            model_status()

    with st.form("booking"):
        first, second, third = st.columns(3)

        with first:
            arrival = st.date_input(
                "Arrival date",
                value=date(2017, 7, 15),
                min_value=date(1900, 1, 1),
                max_value=date(2100, 12, 31),
                key="arrival",
            )
            lead = st.number_input(
                "Lead time (days)", min_value=0, value=21, step=1, key="lead"
            )
            week = st.number_input(
                "Arrival week number",
                min_value=1,
                max_value=53,
                value=28,
                step=1,
                key="week",
                help=(
                    "Use the source PMS/H2 week convention (1–53); "
                    "it is not derived from the date and not assumed ISO."
                ),
            )
            meal = st.text_input("Meal code", value="BB", key="meal")
            room = st.text_input("Reserved room code", value="A", key="room")

        with second:
            adults = st.number_input(
                "Adults", min_value=0, value=2, step=1, key="adults"
            )
            children_status = st.selectbox(
                "Children status",
                ["Unknown", "Known count"],
                key="children_status",
                help="Unknown is not the same as a known count of zero.",
            )
            children = st.number_input(
                "Children (used only if status is Known count)",
                min_value=0,
                value=0,
                step=1,
                key="children",
            )
            babies = st.number_input(
                "Babies", min_value=0, value=0, step=1, key="babies"
            )
            customer = st.text_input(
                "Customer type", value="Transient", key="customer"
            )

        with third:
            repeated = st.checkbox("Returning guest", value=False, key="repeated")
            previous_c = st.number_input(
                "Previous cancellations",
                min_value=0,
                value=0,
                step=1,
                key="previous_c",
            )
            previous_n = st.number_input(
                "Previous noncanceled bookings",
                min_value=0,
                value=0,
                step=1,
                key="previous_n",
            )
            segment = st.text_input(
                "Market segment", value="Direct", key="segment"
            )
            channel = st.text_input(
                "Distribution channel", value="Direct", key="channel"
            )

        submitted = st.form_submit_button("Predict Booking", type="primary")


    if submitted:
        count = st.session_state.get("prediction_count", 0) + 1
        st.session_state["prediction_count"] = count

        if not isinstance(arrival, date):
            state = {
                "count": count,
                "booking": None,
                "notes": [],
                "outcome": {"input_errors": {"Arrival date": "Select an arrival date."}},
            }
            st.error("Select an arrival date, then submit again.")
            st.session_state.pop("prediction_state", None)
            return

        booking = {
            "LeadTime": int(lead),
            "ArrivalDateYear": arrival.year,
            "ArrivalDateMonth": MONTHS[arrival.month - 1],
            "ArrivalDateWeekNumber": int(week),
            "ArrivalDateDayOfMonth": arrival.day,
            "Adults": int(adults),
            "Children": None if children_status == "Unknown" else int(children),
            "Babies": int(babies),
            "Meal": meal,
            "MarketSegment": segment,
            "DistributionChannel": channel,
            "IsRepeatedGuest": int(repeated),
            "PreviousCancellations": int(previous_c),
            "PreviousBookingsNotCanceled": int(previous_n),
            "ReservedRoomType": room,
            "CustomerType": customer,
        }

        notes = []
        if not PERIOD_START <= arrival <= PERIOD_END:
            notes.append(
                "This arrival date is outside the July 2015–August 2017 "
                "source period; the prediction is an extrapolation."
            )

        with st.spinner("Loading saved pipelines and predicting..."):
            outcome = run_submission(booking, BookingInputError)

        st.session_state["prediction_state"] = {
            "count": count,
            "booking": booking,
            "notes": notes,
            "outcome": outcome,
        }

    state = st.session_state.get("prediction_state")
    if state:
        render_prediction(state)


# --------------------------------------------------------------------------
# Application shell
# --------------------------------------------------------------------------


def main():
    st.set_page_config(
        page_title="City Hotel | Booking Insights",
        page_icon="🏨",
        layout="wide",
    )

    assets = ROOT / "app" / "assets"
    logos = {}
    for name in ("uel_logo.jpg", "asu_engineering_logo.jpg"):
        path = assets / name
        if not path.is_file():
            st.error(f"Header logo missing: {path.name}. Copy the supplied assets into app/assets.")
            return
        logos[name] = base64.b64encode(path.read_bytes()).decode("ascii")

    header_html = """
    <style>
    .block-container {max-width:1200px; padding-top:2.5rem;}
    .university-header {
        display:grid; grid-template-columns:150px minmax(0,1fr) 150px;
        align-items:center; gap:18px; padding:20px;
        background:linear-gradient(115deg,#173356,#15798a);
        border:1px solid rgba(255,255,255,.12); border-radius:16px;
        margin:0 0 24px;
    }
    .university-logo {
        display:flex; align-items:center; justify-content:center;
        background:transparent; height:100px; padding:4px;
        box-sizing:border-box;
    }
    .university-logo img {width:100%; height:100%; object-fit:contain; filter:grayscale(1) invert(1); mix-blend-mode:screen;}
    .project-heading {text-align:center; min-width:0;}
    .project-heading .hotel-icon {font-size:25px; line-height:1.2; margin-bottom:8px;}
    .project-heading h1 {
        color:#fff; font-size:clamp(1.3rem,2.6vw,2.15rem);
        font-weight:700; line-height:1.2; margin:0; padding:0;
    }
    [data-testid="stMetricValue"] {font-size:1.6rem;}
    @media(max-width:700px) {
        .university-header {grid-template-columns:72px minmax(0,1fr) 72px; gap:8px; padding:12px;}
        .university-logo {height:70px; padding:5px;}
        .project-heading h1 {font-size:1.15rem;}
        .project-heading .hotel-icon {font-size:21px; margin-bottom:5px;}
    }

    .overview-title {text-align:center; margin:4px 0 24px; font-size:1.9rem;}
    .result-card {min-height:258px; box-sizing:border-box; padding:24px 20px;
        border-radius:16px; border:1px solid rgba(255,255,255,.16);
        box-shadow:0 6px 20px rgba(0,0,0,.10); color:#f8fafc;}
    .regression-card {background:linear-gradient(145deg,#173d70,#142a47); border-top:4px solid #60a5fa;}
    .classification-card {background:linear-gradient(145deg,#114e50,#12363c); border-top:4px solid #2dd4bf;}
    .clustering-card {background:linear-gradient(145deg,#443168,#292340); border-top:4px solid #c4b5fd;}
    .result-card .task-label {font-size:.72rem; font-weight:700; letter-spacing:1.5px; color:#e2e8f0;}
    .result-card h3 {color:#fff; font-size:1.35rem; padding:0; margin:10px 0 5px;}
    .result-card .model-label {font-size:.88rem; color:#e2e8f0; margin:0 0 24px;}
    .score-pair {display:grid; grid-template-columns:1fr 1fr; gap:12px;}
    .score-pair span {display:block; font-size:.76rem; color:#e2e8f0; margin-bottom:6px;}
    .score-pair strong {display:block; font-size:clamp(1.25rem,2vw,1.75rem); font-weight:650; color:#fff;}
    .result-card .card-foot {font-size:.72rem; color:#e2e8f0; margin:20px 0 0; line-height:1.5;}
    </style>
    <div class="university-header">
        <div class="university-logo">
            <img src="data:image/jpeg;base64,__UEL__" alt="University of East London logo">
        </div>
        <div class="project-heading">
            <h1><span aria-hidden="true">🏨</span> City Hotel Booking</h1>
        </div>
        <div class="university-logo">
            <img src="data:image/jpeg;base64,__ASU__" alt="Ain Shams University Faculty of Engineering logo">
        </div>
    </div>
    """
    header_html = header_html.replace("__UEL__", logos["uel_logo.jpg"])
    header_html = header_html.replace("__ASU__", logos["asu_engineering_logo.jpg"])
    st.markdown(header_html, unsafe_allow_html=True)

    pages = {
        "Overview": overview,
        "Data Analysis": analysis,
        "Regression": lambda: supervised("Regression"),
        "Classification": lambda: supervised("Classification"),
        "Clustering": clustering,
        "Booking Prediction": prediction,
    }

    with st.sidebar:
        st.subheader("City Hotel")
        selected = st.radio("Explore", list(pages), key="page")

    with guard("This page could not be displayed."):
        pages[selected]()


if __name__ == "__main__":
    main()