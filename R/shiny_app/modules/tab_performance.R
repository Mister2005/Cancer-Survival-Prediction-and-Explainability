# ──────────────────────────────────────────────────────
# Module: Model Performance
# ──────────────────────────────────────────────────────
library(shiny)
library(shinydashboard)
library(plotly)
library(ggplot2)
library(readr)

# ── UI ──────────────────────────────────────────────
performance_ui <- function(id) {
  ns <- NS(id)
  tagList(
    fluidRow(
      box(
        title = tagList(
          icon("trophy"), " Model Comparison"
        ),
        status = "primary", solidHeader = TRUE,
        width = 12,
        selectInput(
          ns("highlight_metric"),
          "Highlight metric:",
          choices = c(
            "AUC-ROC" = "auc_roc",
            "F1 Score" = "f1_score",
            "Accuracy" = "accuracy",
            "MCC" = "mcc"
          ),
          selected = "auc_roc"
        ),
        tags$p(
          style = paste0(
            "font-size:0.82rem;",
            "color:#94a3b8;",
            "margin-bottom:12px;"
          ),
          textOutput(ns("metric_note"), inline = TRUE)
        ),
        tableOutput(ns("comparison_table"))
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("bullseye"), " ROC Curve Comparison"
        ),
        status = "success", solidHeader = TRUE,
        width = 6,
        tags$div(
          style = paste0(
            "background:#fafafa;",
            "border-radius:8px;",
            "padding:6px;overflow:hidden;"
          ),
          imageOutput(
            ns("roc_plot"), height = "440px"
          )
        )
      ),
      box(
        title = tagList(
          icon("sort-amount-down"),
          " Feature Importance"
        ),
        status = "success", solidHeader = TRUE,
        width = 6,
        tags$div(
          style = paste0(
            "background:#fafafa;",
            "border-radius:8px;",
            "padding:6px;overflow:hidden;"
          ),
          imageOutput(
            ns("feature_plot"), height = "440px"
          )
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("chart-pie"), " Per-Cancer C-Index"
        ),
        status = "info", solidHeader = TRUE,
        width = 12,
        plotlyOutput(
          ns("per_cancer_plot"), height = "400px"
        )
      )
    )
  )
}

# ── Server ──────────────────────────────────────────
performance_server <- function(id, paths) {
  moduleServer(id, function(input, output, session) {

    comp_data <- reactiveFileReader(
      10000, session, paths$model_comparison,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )
    cox_data <- reactiveFileReader(
      10000, session, paths$cox_metrics,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )

    output$metric_note <- renderText({
      label <- c(
        auc_roc = "AUC-ROC",
        f1_score = "F1 Score",
        accuracy = "Accuracy",
        mcc = "MCC"
      )
      paste(
        "Viewing",
        label[[input$highlight_metric]],
        "from the latest output metrics."
      )
    })

    # ── Comparison table ────────────────────────────
    output$comparison_table <- renderTable({
      df <- comp_data()
      validate(need(
        nrow(df) > 0, "No model comparison data."
      ))
      df
    }, striped = TRUE, hover = TRUE,
    width = "100%", digits = 3)

    # ── ROC curves (static image) ───────────────────
    output$roc_plot <- renderImage({
      roc_path <- paths$roc_plot
      validate(need(
        file.exists(roc_path),
        "ROC curve image not found."
      ))
      list(
        src = normalizePath(roc_path),
        contentType = "image/png",
        width = "100%",
        height = "100%",
        style = "object-fit: contain;",
        alt = "ROC Curves"
      )
    }, deleteFile = FALSE)

    # ── Feature importance (static image) ───────────
    output$feature_plot <- renderImage({
      fi_path <- paths$feature_importance
      validate(need(
        file.exists(fi_path),
        "Feature importance not found."
      ))
      list(
        src = normalizePath(fi_path),
        contentType = "image/png",
        width = "100%",
        height = "100%",
        style = "object-fit: contain;",
        alt = "Feature Importance"
      )
    }, deleteFile = FALSE)

    # ── Per-cancer C-index chart ────────────────────
    output$per_cancer_plot <- renderPlotly({
      df <- cox_data()
      validate(need(
        nrow(df) > 0,
        "No Cox model metrics available."
      ))
      # Detect column names dynamically
      val_col <- if ("c_index" %in% names(df)) {
        "c_index"
      } else if ("concordance" %in% names(df)) {
        "concordance"
      } else {
        names(df)[2]
      }
      # The cox CSV has row names in column 1
      grp_col <- names(df)[1]

      p <- ggplot(
        df,
        aes(
          x = .data[[grp_col]],
          y = .data[[val_col]]
        )
      ) +
        geom_col(
          fill = "#6366f1", alpha = 0.85, width = 0.5
        ) +
        labs(
          title = "Cox PH C-Index by Cancer Type",
          x = NULL, y = val_col
        ) +
        ylim(0, 1) +
        theme_minimal(base_size = 13) +
        theme(
          plot.background = element_rect(
            fill = "transparent", colour = NA
          ),
          panel.background = element_rect(
            fill = "transparent", colour = NA
          ),
          text = element_text(color = "#cbd5e1"),
          axis.text = element_text(color = "#94a3b8"),
          panel.grid.minor = element_blank(),
          plot.margin = margin(10, 10, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 60, l = 60, t = 50, r = 20
          )
        )
    })
  })
}
