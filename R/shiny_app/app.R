# ──────────────────────────────────────────────────────
# Cancer Survival Prediction — Shiny Dashboard
# Run with:  shiny::runApp("R/shiny_app/")
# ──────────────────────────────────────────────────────

library(shiny)
library(shinydashboard)
library(plotly)
library(ggplot2)
library(dplyr)
library(readr)
library(DT)
library(survival)
library(survminer)

# ── Source Modules ──────────────────────────────────
source("modules/tab_explorer.R")
source("modules/tab_predictor.R")
source("modules/tab_shap.R")
source("modules/tab_performance.R")
source("modules/tab_treatment.R")

# Suppress lintr warnings for module functions that are
# defined via source() at runtime.
utils::globalVariables(c(
  "explorer_ui", "explorer_server",
  "predictor_ui", "predictor_server",
  "shap_ui", "shap_server",
  "performance_ui", "performance_server",
  "treatment_ui", "treatment_server"
))

# ── Resolve project root ────────────────────────────
app_root <- normalizePath(
  file.path(getwd(), "..", ".."),
  mustWork = FALSE
)
if (!dir.exists(file.path(app_root, "outputs"))) {
  app_root <- getwd()
}

# ── File path registry ──────────────────────────────
app_paths <- list(
  outputs = file.path(app_root, "outputs"),
  figures = file.path(app_root, "outputs", "figures"),
  q1 = file.path(
    app_root, "outputs", "q1_cohort_summary.csv"
  ),
  q2 = file.path(
    app_root, "outputs", "q2_survival_by_stage.csv"
  ),
  q3 = file.path(
    app_root, "outputs",
    "q3_5yr_survival_distribution.csv"
  ),
  q4 = file.path(
    app_root, "outputs",
    "q4_demographic_distribution.csv"
  ),
  q5 = file.path(
    app_root, "outputs",
    "q5_event_distribution.csv"
  ),
  model_comparison = file.path(
    app_root, "outputs", "model_comparison.csv"
  ),
  cox_metrics = file.path(
    app_root, "outputs", "cox_model_metrics.csv"
  ),
  shap_values = file.path(
    app_root, "outputs", "shap_values.csv"
  ),
  shap_top = list(
    BRCA = file.path(
      app_root, "outputs",
      "shap_top_features_BRCA.csv"
    ),
    LUAD = file.path(
      app_root, "outputs",
      "shap_top_features_LUAD.csv"
    ),
    PRAD = file.path(
      app_root, "outputs",
      "shap_top_features_PRAD.csv"
    )
  ),
  km_plot = file.path(
    app_root, "outputs", "figures",
    "kaplan_meier_curves.png"
  ),
  roc_plot = file.path(
    app_root, "outputs", "figures",
    "roc_curves_comparison.png"
  ),
  feature_importance = file.path(
    app_root, "outputs", "figures",
    "feature_importance.png"
  ),
  shap_beeswarm = file.path(
    app_root, "outputs", "figures",
    "shap_beeswarm.png"
  ),
  shap_global = file.path(
    app_root, "outputs", "figures",
    "shap_global_importance.png"
  ),
  shap_waterfall = file.path(
    app_root, "outputs", "figures",
    "shap_waterfall_sample0.png"
  ),
  test_features = file.path(
    app_root, "data", "processed",
    "test_features.parquet"
  ),
  model = file.path(
    app_root, "artifacts",
    "xgboost_model.joblib"
  ),
  causal_effects = file.path(
    app_root, "outputs",
    "causal_effects.csv"
  ),
  causal_summary = file.path(
    app_root, "outputs",
    "causal_summary.json"
  ),
  counterfactuals = file.path(
    app_root, "outputs",
    "counterfactual_scenarios.csv"
  )
)

# ── Helpers ─────────────────────────────────────────
read_optional_csv <- function(path) {
  if (file.exists(path)) {
    readr::read_csv(path, show_col_types = FALSE)
  } else {
    data.frame()
  }
}

# ── Model context (reticulate bridge) ───────────────
model_ctx <- new.env(parent = emptyenv())
model_ctx$ready <- FALSE
model_ctx$error <- NULL
model_ctx$sample_ids <- character(0)
model_ctx$predict_sample <- function(sid) NA_real_

init_model <- function(paths) {
  model_ctx$ready <- FALSE
  model_ctx$error <- NULL
  model_ctx$sample_ids <- character(0)
  model_ctx$predict_sample <- function(sid) NA_real_

  model_file <- paths$model
  test_file <- paths$test_features
  if (!file.exists(model_file) ||
    !file.exists(test_file)) { # nolint
    model_ctx$error <- paste(
      "Model artifacts not found.",
      "Run Phase 3 and Phase 5."
    )
    return(model_ctx)
  }

  if (!requireNamespace("reticulate", quietly = TRUE)) {
    model_ctx$error <- paste(
      "R package 'reticulate'",
      "is not installed."
    )
    return(model_ctx)
  }

  py_exe <- Sys.getenv("PYTHON_EXE")
  if (nzchar(py_exe)) {
    reticulate::use_python(py_exe, required = FALSE)
  }

  tryCatch(
    {
      pd <- reticulate::import("pandas", delay_load = TRUE, convert = FALSE)
      jl <- reticulate::import("joblib", delay_load = TRUE)

      model_ctx$model <- jl$load(paths$model)
      test_df <- pd$read_parquet(paths$test_features)
      cols <- reticulate::py_to_r(
        test_df$columns$tolist()
      )
      if ("target" %in% cols) {
        test_df <- test_df$drop(columns = list("target"))
      }

      model_ctx$test_df <- test_df
      model_ctx$sample_ids <- reticulate::py_to_r(
        test_df$index$astype("str")$tolist()
      )
      model_ctx$predict_sample <- function(sid) {
        if (is.null(sid) || is.na(sid)) {
          return(NA_real_)
        }
        if (!(sid %in% model_ctx$sample_ids)) {
          return(NA_real_)
        }
        row <- test_df$loc[[sid]]
        row_df <- row$to_frame()$T
        prob <- reticulate::py_to_r(
          model_ctx$model$predict_proba(row_df)
        )
        as.numeric(prob[1, 2])
      }
      model_ctx$ready <- TRUE
    },
    error = function(e) {
      model_ctx$error <- conditionMessage(e)
    }
  )

  model_ctx
}

# ── Source modules ──────────────────────────────────
source("modules/tab_explorer.R", local = TRUE)
source("modules/tab_predictor.R", local = TRUE)
source("modules/tab_shap.R", local = TRUE)
source("modules/tab_performance.R", local = TRUE)
source("modules/tab_treatment.R", local = TRUE)

# ── CSS Theme ───────────────────────────────────────
app_css <- tags$head(
  tags$link(
    rel = "preconnect",
    href = "https://fonts.googleapis.com"
  ),
  tags$link(
    rel = "stylesheet",
    href = paste0(
      "https://fonts.googleapis.com/css2",
      "?family=Inter:wght@400;500;600;700;800",
      "&display=swap"
    )
  ),
  tags$style(HTML("
    * { box-sizing: border-box; }
    body, .content-wrapper, .right-side {
      background: #0f172a;
      color: #e2e8f0;
      font-family: 'Inter', sans-serif;
    }

    /* Header & Sidebar */
    .main-header .logo,
    .main-header .navbar,
    .skin-black .main-header .navbar,
    .skin-black .main-header .logo {
      background: #0f172a;
      border-bottom: 1px solid rgba(148,163,184,0.08);
    }
    .main-sidebar {
      background: #0f172a;
      border-right: 1px solid rgba(148,163,184,0.08);
    }
    .sidebar-menu > li > a {
      color: #94a3b8;
      border-left: 3px solid transparent;
      transition: all 0.2s ease;
    }
    .sidebar-menu > li.active > a,
    .sidebar-menu > li:hover > a {
      color: #e0e7ff;
      background: rgba(99,102,241,0.10);
      border-left-color: #818cf8;
    }

    /* Boxes */
    .box {
      background: #1e293b;
      border: 1px solid rgba(148,163,184,0.08);
      border-radius: 12px;
      box-shadow: 0 4px 12px rgba(0,0,0,0.15);
      color: #e2e8f0;
    }
    .box .box-header { color: #f1f5f9; }
    .box-header .box-title { color: #f1f5f9 !important; }

    /* Value Boxes */
    .small-box {
      border-radius: 12px;
      box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .small-box .inner h3 {
      color: #fff !important;
      font-weight: 800;
      font-size: 2.4rem;
    }
    .small-box .inner p,
    .small-box .icon {
      color: rgba(255,255,255,0.85) !important;
    }

    /* Info Boxes */
    .info-box {
      border-radius: 12px;
      background: #1e293b;
      border: 1px solid rgba(148,163,184,0.08);
    }

    /* Buttons */
    .btn-primary {
      background: #6366f1;
      border: none;
      border-radius: 8px;
    }
    .btn-primary:hover { background: #818cf8; }
    .btn-success {
      background: #10b981;
      border: none;
      border-radius: 8px;
    }
    .btn-success:hover { background: #34d399; }

    /* Inputs */
    .selectize-input,
    .selectize-dropdown,
    .form-control {
      border: 1px solid rgba(148,163,184,0.15) !important;
      background: #1e293b !important;
      color: #e2e8f0 !important;
      border-radius: 8px !important;
    }
    .selectize-input.focus,
    .form-control:focus {
      border-color: #6366f1 !important;
      box-shadow: 0 0 0 2px rgba(99,102,241,0.15)
        !important;
    }

    /* Tables */
    .table,
    .table > thead > tr > th,
    .table > tbody > tr > td {
      color: #cbd5e1;
      border-color: rgba(148,163,184,0.08) !important;
    }
    .table > thead > tr > th {
      font-weight: 600;
      text-transform: uppercase;
      font-size: 0.75rem;
      letter-spacing: 0.04em;
      color: #94a3b8;
    }
    .table-striped > tbody > tr:nth-of-type(odd) {
      background: rgba(148,163,184,0.03);
    }

    /* Links */
    a { color: #818cf8; }
    hr { border-top: 1px solid rgba(148,163,184,0.10); }
    .nav-tabs-custom > .nav-tabs > li.active > a {
      color: #818cf8;
    }

    /* Overview Cards */
    .overview-card {
      background: #1e293b;
      border: 1px solid rgba(148,163,184,0.08);
      border-radius: 10px;
      padding: 18px;
    }
    .overview-card h4 {
      margin: 0 0 6px;
      color: #e0e7ff;
      font-weight: 700;
      font-size: 0.95rem;
    }
    .overview-card p {
      margin: 0;
      color: #94a3b8;
      font-size: 0.84rem;
      line-height: 1.5;
    }
  "))
)

# ── Overview HTML ───────────────────────────────────
overview_html <- HTML(paste0(
  "<div style='padding:8px 0;'>",
  "<h3 style='margin:0 0 6px;font-weight:800;",
  "color:#e0e7ff;'>",
  "Cancer Survival Prediction &amp; ",
  "Explainability</h3>",
  "<p style='font-size:15px;line-height:1.7;",
  "color:#94a3b8;max-width:800px;'>",
  "An interactive dashboard for exploring ",
  "TCGA-derived survival analysis, ",
  "patient-level scoring, SHAP interpretation, ",
  "and model performance.</p>",
  "<div style='display:grid;",
  "grid-template-columns:",
  "repeat(auto-fit,minmax(220px,1fr));",
  "gap:14px;margin-top:18px;'>",
  "<div class='overview-card'>",
  "<h4>&#128300; Dataset Explorer</h4>",
  "<p>Switch cohorts, review Kaplan-Meier ",
  "trends, and inspect stage-level ",
  "survival patterns.</p></div>",
  "<div class='overview-card'>",
  "<h4>&#129657; Survival Predictor</h4>",
  "<p>Adjust clinical inputs and generate ",
  "an interactive risk score with an ",
  "updated survival curve.</p></div>",
  "<div class='overview-card'>",
  "<h4>&#129504; SHAP Explanations</h4>",
  "<p>Load a sample to see the strongest ",
  "local and global contributors to ",
  "the prediction.</p></div>",
  "<div class='overview-card'>",
  "<h4>&#128200; Model Performance</h4>",
  "<p>Compare model metrics and review ",
  "the cancer-specific performance ",
  "profile.</p></div>",
  "</div></div>"
))

# ── UI ──────────────────────────────────────────────
ui <- dashboardPage(
  title = "Cancer Survival Prediction",
  skin = "black",
  dashboardHeader(
    title = tagList(
      icon("dna"),
      "Cancer Survival Prediction"
    ),
    titleWidth = 320
  ),
  dashboardSidebar(
    sidebarMenu(
      menuItem("Dashboard",
        tabName = "dashboard",
        icon = icon("dashboard")
      ),
      menuItem("Dataset Explorer",
        tabName = "explorer",
        icon = icon("microscope")
      ),
      menuItem("Treatment Simulator",
        tabName = "treatment",
        icon = icon("pills")
      ),
      menuItem("Survival Predictor",
        tabName = "predictor",
        icon = icon("stethoscope")
      ),
      menuItem("SHAP Explanations",
        tabName = "shap",
        icon = icon("brain")
      ),
      menuItem("Model Performance",
        tabName = "performance",
        icon = icon("chart-line")
      ),
      hr(),
      tags$div(HTML(paste0(
        "<div style='padding:12px;'>",
        "<h4 style='color:#e0e7ff;",
        "font-weight:700;margin:0 0 6px;'>",
        "About</h4>",
        "<p style='color:#64748b;",
        "font-size:0.82rem;line-height:1.6;'>",
        "Precision oncology prediction system ",
        "using TCGA genomic data.</p>",
        "<p style='color:#475569;",
        "font-size:0.75rem;'>",
        "Version 1.0 | May 2026</p>",
        "</div>"
      )))
    ),
    width = 280
  ),
  dashboardBody(
    app_css,
    tabItems(
      tabItem(
        tabName = "dashboard",
        fluidRow(
          valueBoxOutput("total_samples", width = 4),
          valueBoxOutput("model_auc", width = 4),
          valueBoxOutput("cancer_types", width = 4)
        ),
        fluidRow(
          infoBoxOutput("data_status", width = 12)
        ),
        fluidRow(
          box(
            title = "Project Overview",
            status = "primary",
            solidHeader = TRUE,
            width = 12,
            overview_html
          )
        )
      ),
      tabItem(
        tabName = "explorer",
        explorer_ui("explorer")
      ),
      tabItem(
        tabName = "treatment",
        treatment_ui("treatment")
      ),
      tabItem(
        tabName = "predictor",
        predictor_ui("predictor")
      ),
      tabItem(
        tabName = "shap",
        shap_ui("shap")
      ),
      tabItem(
        tabName = "performance",
        performance_ui("performance")
      )
    )
  )
)

# ── Server ──────────────────────────────────────────
server <- function(input, output, session) {
  init_model(app_paths)

  cohort_data <- reactiveFileReader(
    10000, session,
    app_paths$q1, read_optional_csv
  )
  comparison_data <- reactiveFileReader(
    10000, session,
    app_paths$model_comparison, read_optional_csv
  )

  output$total_samples <- renderValueBox({
    df <- cohort_data()
    total <- if (nrow(df) > 0) {
      sum(df$total_samples, na.rm = TRUE)
    } else {
      0
    }
    valueBox(
      total, "Total Samples",
      icon = icon("flask"), color = "teal"
    )
  })

  output$model_auc <- renderValueBox({
    df <- comparison_data()
    auc_val <- if (nrow(df) > 0) {
      max(df$auc_roc, na.rm = TRUE)
    } else {
      NA_real_
    }
    label <- if (is.na(auc_val)) {
      "--"
    } else {
      sprintf("%.3f", auc_val)
    }
    valueBox(
      label, "Model AUC-ROC",
      icon = icon("chart-line"),
      color = "light-blue"
    )
  })

  output$cancer_types <- renderValueBox({
    df <- cohort_data()
    ct <- if (nrow(df) > 0) {
      length(unique(df$cancer_type))
    } else {
      0
    }
    valueBox(
      ct, "Cancer Types",
      icon = icon("layer-group"),
      color = "aqua"
    )
  })

  output$data_status <- renderInfoBox({
    required <- c(
      app_paths$q1, app_paths$q2,
      app_paths$q3, app_paths$model_comparison
    )
    avail <- sum(file.exists(required))
    clr <- if (avail == length(required)) {
      "green"
    } else {
      "yellow"
    }
    infoBox(
      "Data Status",
      sprintf(
        "%d / %d outputs found",
        avail, length(required)
      ),
      icon = icon("database"),
      color = clr
    )
  })

  explorer_server("explorer", app_paths) # nolint
  treatment_server("treatment", app_paths) # nolint
  predictor_server("predictor", app_paths, model_ctx) # nolint
  shap_server("shap", app_paths, model_ctx) # nolint
  performance_server("performance", app_paths) # nolint
}

shinyApp(ui, server)
