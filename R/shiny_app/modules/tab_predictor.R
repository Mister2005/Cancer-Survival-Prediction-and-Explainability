# ──────────────────────────────────────────────────────
# Module: Survival Predictor
# ──────────────────────────────────────────────────────
library(shiny)
library(shinydashboard)
library(plotly)

# ── UI ──────────────────────────────────────────────
predictor_ui <- function(id) {
  ns <- NS(id)
  tagList(
    fluidRow(
      box(
        title = tagList(
          icon("user-md"), " Patient Information"
        ),
        status = "primary", solidHeader = TRUE,
        width = 5,
        radioButtons(
          ns("pred_mode"), "Prediction Mode:",
          choices = c(
            "Model-backed (sample)" = "model",
            "Clinical demo inputs" = "demo"
          ),
          selected = "model"
        ),
        conditionalPanel(
          condition = sprintf(
            "input['%s'] == 'model'", ns("pred_mode")
          ),
          tags$label("Sample ID:"),
          selectizeInput(
            ns("sample_id"), label = NULL,
            choices = NULL,
            options = list(placeholder = "Loading...")
          )
        ),
        conditionalPanel(
          condition = sprintf(
            "input['%s'] == 'demo'", ns("pred_mode")
          ),
          sliderInput(
            ns("age"), "Age (years):",
            min = 20, max = 90, value = 60, step = 1
          ),
          selectInput(
            ns("cancer_type"), "Cancer Type:",
            choices = c("BRCA", "LUAD", "PRAD")
          ),
          selectInput(
            ns("stage"), "Stage:",
            choices = c(
              "Stage I", "Stage II",
              "Stage III", "Stage IV"
            )
          )
        ),
        actionButton(
          ns("predict_btn"), "Predict Survival",
          icon = icon("calculator"),
          class = "btn-success btn-block"
        ),
        tags$div(
          style = paste0(
            "margin-top:10px;",
            "font-size:0.82rem;",
            "color:#64748b;"
          ),
          textOutput(ns("model_status"))
        )
      ),
      box(
        title = tagList(
          icon("heartbeat"), " Prediction Result"
        ),
        status = "primary", solidHeader = TRUE,
        width = 7,
        fluidRow(
          column(
            6,
            tags$div(
              style = paste0(
                "text-align:center;padding:18px;",
                "background:#1e293b;",
                "border-radius:10px;",
                "border:1px solid ",
                "rgba(148,163,184,0.08);"
              ),
              tags$p(
                style = paste0(
                  "font-size:0.75rem;",
                  "text-transform:uppercase;",
                  "color:#94a3b8;margin-bottom:6px;"
                ),
                "5-Year Survival"
              ),
              tags$h2(
                style = paste0(
                  "font-weight:800;margin:0;",
                  "color:#e0e7ff;"
                ),
                textOutput(
                  ns("five_yr_surv"), inline = TRUE
                )
              )
            )
          ),
          column(
            6,
            tags$div(
              style = paste0(
                "text-align:center;padding:18px;",
                "background:#1e293b;",
                "border-radius:10px;",
                "border:1px solid ",
                "rgba(148,163,184,0.08);"
              ),
              tags$p(
                style = paste0(
                  "font-size:0.75rem;",
                  "text-transform:uppercase;",
                  "color:#94a3b8;margin-bottom:6px;"
                ),
                "Risk Group"
              ),
              tags$h2(
                style = "font-weight:800;margin:0;",
                textOutput(
                  ns("risk_group"), inline = TRUE
                )
              )
            )
          )
        ),
        tags$div(
          style = paste0(
            "margin-top:14px;padding:10px 14px;",
            "background:rgba(99,102,241,0.06);",
            "border-radius:8px;",
            "border-left:3px solid #6366f1;"
          ),
          tags$p(
            style = paste0(
              "margin:0;font-size:0.82rem;",
              "color:#94a3b8;"
            ),
            tags$strong("Note:"),
            paste(
              "Model-backed scoring uses saved",
              "artifacts; demo mode is a",
              "fallback for UI testing."
            )
          )
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("chart-line"),
          " Predicted Survival Curve"
        ),
        status = "success", solidHeader = TRUE,
        width = 12,
        plotlyOutput(
          ns("survival_curve"), height = "440px"
        )
      )
    )
  )
}

# ── Server ──────────────────────────────────────────
predictor_server <- function(id, paths, model_ctx) {
  moduleServer(id, function(input, output, session) {

    observe({
      if (length(model_ctx$sample_ids) > 0) {
        updateSelectizeInput(
          session, "sample_id",
          choices = model_ctx$sample_ids,
          server = TRUE
        )
      }
    })

    output$model_status <- renderText({
      if (!is.null(model_ctx$error)) {
        paste("Model not ready:", model_ctx$error)
      } else if (model_ctx$ready) {
        sprintf(
          "Model loaded (%d samples).",
          length(model_ctx$sample_ids)
        )
      } else {
        "Model loading..."
      }
    })

    risk_prob <- reactiveVal(NA_real_)

    observeEvent(input$predict_btn, {
      if (input$pred_mode == "model") {
        prob <- model_ctx$predict_sample(
          input$sample_id
        )
        risk_prob(prob)
      } else {
        base <- c(
          BRCA = 0.30, LUAD = 0.55, PRAD = 0.15
        )
        stage_mult <- c(
          "Stage I" = 0.7, "Stage II" = 1.0,
          "Stage III" = 1.4, "Stage IV" = 1.9
        )
        age_adj <- (input$age - 50) * 0.004
        prob <- min(1, max(
          0,
          base[[input$cancer_type]] *
            stage_mult[[input$stage]] + age_adj
        ))
        risk_prob(prob)
      }
    })

    output$five_yr_surv <- renderText({
      p <- risk_prob()
      if (is.na(p)) {
        "--"
      } else {
        sprintf("%.1f%%", (1 - p) * 100)
      }
    })

    output$risk_group <- renderText({
      p <- risk_prob()
      if (is.na(p)) {
        "--"
      } else if (p > 0.5) {
        "HIGH"
      } else {
        "LOW"
      }
    })

    output$survival_curve <- renderPlotly({
      p <- risk_prob()
      t_seq <- seq(0, 2000, by = 50)
      if (is.na(p)) {
        lam <- 0.0004
      } else {
        lam <- -log(max(1 - p, 0.01)) / 1826
      }
      surv <- exp(-lam * t_seq)
      low_surv <- exp(-0.0002 * t_seq)
      high_surv <- exp(-0.0006 * t_seq)

      plot_ly(type = "scatter", mode = "lines") |>
        add_trace(
          x = t_seq, y = surv,
          name = "Patient",
          line = list(color = "#22d3ee", width = 3)
        ) |>
        add_trace(
          x = t_seq, y = high_surv,
          name = "High Risk",
          line = list(
            color = "#f87171", width = 2, dash = "dash"
          )
        ) |>
        add_trace(
          x = t_seq, y = low_surv,
          name = "Low Risk",
          line = list(
            color = "#34d399", width = 2, dash = "dot"
          )
        ) |>
        plotly::layout(
          title = list(
            text = "Predicted Survival vs Risk Groups",
            font = list(color = "#e2e8f0", size = 15)
          ),
          xaxis = list(
            title = "Time (days)",
            color = "#94a3b8",
            gridcolor = "rgba(148,163,184,0.08)"
          ),
          yaxis = list(
            title = "Survival Probability",
            color = "#94a3b8",
            range = c(0, 1.05),
            gridcolor = "rgba(148,163,184,0.08)"
          ),
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          legend = list(
            font = list(color = "#94a3b8")
          ),
          margin = list(
            b = 60, l = 60, t = 50, r = 20
          )
        )
    })
  })
}
