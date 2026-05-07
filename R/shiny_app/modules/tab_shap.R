# ──────────────────────────────────────────────────────
# Module: SHAP Explanations
# ──────────────────────────────────────────────────────
library(shiny)
library(shinydashboard)
library(plotly)
library(ggplot2)
library(dplyr)
library(readr)
library(DT)

# ── UI ──────────────────────────────────────────────
shap_ui <- function(id) {
  ns <- NS(id)
  tagList(
    fluidRow(
      box(
        title = tagList(
          icon("sliders-h"), " Controls"
        ),
        status = "primary", solidHeader = TRUE,
        width = 4,
        selectInput(
          ns("cancer_type"), "Cancer Type:",
          choices = c("BRCA", "LUAD", "PRAD"),
          selected = "BRCA"
        ),
        numericInput(
          ns("top_n"), "Top N features:",
          value = 15, min = 5, max = 40, step = 1
        ),
        hr(),
        selectizeInput(
          ns("sample_id"),
          "Sample for Waterfall:",
          choices = NULL,
          options = list(placeholder = "Select...")
        ),
        actionButton(
          ns("explain_btn"), "Explain Sample",
          icon = icon("search"),
          class = "btn-primary btn-block"
        )
      ),
      box(
        title = tagList(
          icon("chart-bar"),
          " Global Feature Importance"
        ),
        status = "success", solidHeader = TRUE,
        width = 8,
        plotlyOutput(
          ns("global_importance"),
          height = "460px"
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("water"), " SHAP Beeswarm"
        ),
        status = "info", solidHeader = TRUE,
        width = 6,
        tags$div(
          style = paste0(
            "background:#fafafa;",
            "border-radius:8px;",
            "padding:6px;",
            "overflow:hidden;"
          ),
          imageOutput(
            ns("beeswarm_plot"),
            height = "460px"
          )
        )
      ),
      box(
        title = tagList(
          icon("chart-area"), " Waterfall Plot"
        ),
        status = "info", solidHeader = TRUE,
        width = 6,
        plotlyOutput(
          ns("waterfall_plot"),
          height = "500px"
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("table"), " Top SHAP Values"
        ),
        status = "primary", solidHeader = TRUE,
        width = 12,
        DT::dataTableOutput(ns("shap_table"))
      )
    )
  )
}

# ── Server ──────────────────────────────────────────
shap_server <- function(id, paths, model_ctx) {
  moduleServer(id, function(input, output, session) {
    # Load SHAP values CSV
    shap_data <- reactiveFileReader(
      10000, session, paths$shap_values,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )

    observe({
      if (length(model_ctx$sample_ids) > 0) {
        updateSelectizeInput(
          session, "sample_id",
          choices = model_ctx$sample_ids,
          server = TRUE
        )
      }
    })

    # Top features for selected cancer type
    top_features <- reactive({
      ct <- input$cancer_type
      shap_path <- paths$shap_top[[ct]]
      if (!is.null(shap_path) &&
        file.exists(shap_path)) { # nolint
        readr::read_csv(
          shap_path,
          show_col_types = FALSE
        )
      } else {
        df <- shap_data()
        if (nrow(df) == 0) {
          return(data.frame())
        }
        num_cols <- colnames(
          df[vapply(df, is.numeric, logical(1))]
        )
        if (length(num_cols) == 0) {
          return(data.frame())
        }
        importance <- vapply(
          df[num_cols],
          function(x) mean(abs(x), na.rm = TRUE),
          numeric(1)
        )
        result <- data.frame(
          feature = names(importance),
          mean_abs_shap = as.numeric(importance)
        )
        result <- result[
          order(-result$mean_abs_shap),
        ]
        utils::head(result, input$top_n)
      }
    })

    # ── Global importance chart ─────────────────────
    output$global_importance <- renderPlotly({
      df <- top_features()
      validate(need(
        nrow(df) > 0, "No SHAP data available."
      ))
      n <- min(input$top_n, nrow(df))
      df <- utils::head(df, n)
      val_col <- intersect(
        names(df),
        c("mean_abs_shap", "importance", "mean_shap")
      )
      if (length(val_col) == 0) {
        return(NULL)
      }
      val_col <- val_col[1]
      df$feature <- factor(
        df$feature,
        levels = rev(df$feature)
      )

      p <- ggplot(
        df,
        aes(
          x = .data[[val_col]],
          y = .data[["feature"]]
        )
      ) +
        geom_col(
          fill = "#818cf8", alpha = 0.85, width = 0.6
        ) +
        labs(
          title = paste(
            "Top", n, "Features -", input$cancer_type
          ),
          x = "Mean |SHAP|", y = NULL
        ) +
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
          plot.margin = margin(10, 15, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 50, l = 100, t = 50, r = 20
          )
        )
    })

    # ── Beeswarm plot (static image) ────────────────
    output$beeswarm_plot <- renderImage(
      {
        img <- paths$shap_beeswarm
        validate(need(
          file.exists(img),
          "Beeswarm plot not generated yet."
        ))
        list(
          src = normalizePath(img),
          contentType = "image/png",
          width = "100%",
          height = "100%",
          style = "object-fit: contain;",
          alt = "SHAP Beeswarm"
        )
      },
      deleteFile = FALSE
    )

    # ── Waterfall plot ──────────────────────────────
    output$waterfall_plot <- renderPlotly({
      df <- shap_data()
      validate(need(
        nrow(df) > 0, "No SHAP values. Run Phase 5."
      ))

      n <- input$top_n
      num_cols <- colnames(
        df[vapply(df, is.numeric, logical(1))]
      )
      if (length(num_cols) == 0) {
        return(NULL)
      }

      row_vals <- as.numeric(df[1, num_cols])
      vals <- setNames(abs(row_vals), num_cols)
      vals <- sort(vals, decreasing = TRUE)
      vals <- utils::head(vals, n)

      feat_df <- data.frame(
        feature = factor(
          names(vals),
          levels = rev(names(vals))
        ),
        value = as.numeric(vals)
      )

      p <- ggplot(
        feat_df,
        aes(
          x = .data[["value"]],
          y = .data[["feature"]]
        )
      ) +
        geom_col(
          fill = "#6366f1", alpha = 0.85, width = 0.55
        ) +
        labs(
          title = "SHAP Waterfall",
          x = "|SHAP value|", y = NULL
        ) +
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
          plot.margin = margin(10, 15, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 50, l = 100, t = 50, r = 20
          )
        )
    })

    # ── SHAP data table ─────────────────────────────
    output$shap_table <- DT::renderDataTable({
      df <- top_features()
      validate(need(
        nrow(df) > 0, "No SHAP feature table."
      ))
      DT::datatable(
        df,
        options = list(
          pageLength = 15, scrollX = TRUE
        ),
        rownames = FALSE,
        style = "bootstrap"
      )
    })
  })
}
