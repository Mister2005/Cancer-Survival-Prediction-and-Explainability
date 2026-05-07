# ──────────────────────────────────────────────────────
# Module: Dataset Explorer
# ──────────────────────────────────────────────────────
library(shiny)
library(shinydashboard)
library(plotly)
library(ggplot2)
library(dplyr)
library(readr)

# ── UI ──────────────────────────────────────────────
explorer_ui <- function(id) {
  ns <- NS(id)
  tagList(
    fluidRow(
      box(
        title = tagList(icon("filter"), " Cohort"),
        status = "primary", solidHeader = TRUE,
        width = 4,
        selectInput(
          ns("cancer_type"), "Cancer Type:",
          choices = "All"
        ),
        actionButton(
          ns("update_btn"), "Update",
          icon = icon("sync"),
          class = "btn-primary btn-block"
        )
      ),
      box(
        title = tagList(icon("table"), " Summary"),
        status = "primary", solidHeader = TRUE,
        width = 8,
        tableOutput(ns("cohort_table"))
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("chart-area"), " Kaplan-Meier Curves"
        ),
        status = "success", solidHeader = TRUE,
        width = 12,
        tags$div(
          style = paste0(
            "background:#fafafa;",
            "border-radius:8px;",
            "padding:6px;overflow:hidden;"
          ),
          imageOutput(ns("km_plot"), height = "520px")
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("chart-bar"),
          " Event Rate by Stage"
        ),
        status = "success", solidHeader = TRUE,
        width = 6,
        plotlyOutput(
          ns("stage_plot"),
          height = "480px"
        )
      ),
      box(
        title = tagList(
          icon("th-list"), " Patients per Stage"
        ),
        status = "success", solidHeader = TRUE,
        width = 6,
        plotlyOutput(
          ns("followup_plot"),
          height = "480px"
        )
      )
    ),
    fluidRow(
      box(
        title = tagList(
          icon("users"),
          " Samples per Cancer Type"
        ),
        status = "info", solidHeader = TRUE,
        width = 12,
        plotlyOutput(ns("demo_plot"), height = "380px")
      )
    )
  )
}

# ── Server ──────────────────────────────────────────
explorer_server <- function(id, paths) {
  moduleServer(id, function(input, output, session) {
    # Reactive file readers
    cohort_data <- reactiveFileReader(
      10000, session, paths$q1,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )
    stage_data <- reactiveFileReader(
      10000, session, paths$q2,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )
    demo_data <- reactiveFileReader(
      10000, session, paths$q4,
      function(f) {
        if (file.exists(f)) {
          readr::read_csv(f, show_col_types = FALSE)
        } else {
          data.frame()
        }
      }
    )

    active_cancer <- reactiveVal("All")

    observe({
      df <- cohort_data()
      if (nrow(df) > 0 &&
        "cancer_type" %in% names(df)) { # nolint: indentation_linter.
        types <- c("All", unique(df$cancer_type))
        updateSelectInput(
          session, "cancer_type",
          choices = types,
          selected = "All"
        )
      }
    })

    observeEvent(input$update_btn,
      {
        active_cancer(input$cancer_type)
      },
      ignoreInit = FALSE
    )

    # ── Cohort summary table ────────────────────────
    output$cohort_table <- renderTable(
      {
        df <- cohort_data()
        validate(need(
          nrow(df) > 0, "No cohort data available."
        ))
        ct <- active_cancer()
        if (ct != "All") {
          df <- df[df$cancer_type == ct, ]
        }

        n_samples <- sum(df$total_samples, na.rm = TRUE)
        n_events <- sum(df$total_events, na.rm = TRUE)
        rate <- if (n_samples > 0) {
          sprintf("%.1f%%", n_events / n_samples * 100)
        } else {
          "N/A"
        }
        avg_age <- if ("avg_age" %in% names(df)) {
          round(mean(df$avg_age, na.rm = TRUE), 1)
        } else {
          NA_real_
        }
        avg_fu <- if ("avg_followup_days" %in% names(df)) {
          round(
            mean(df$avg_followup_days, na.rm = TRUE), 1
          )
        } else {
          NA_real_
        }
        min_fu <- if ("min_followup_days" %in% names(df)) {
          min(df$min_followup_days, na.rm = TRUE)
        } else {
          NA_real_
        }
        max_fu <- if ("max_followup_days" %in% names(df)) {
          max(df$max_followup_days, na.rm = TRUE)
        } else {
          NA_real_
        }

        data.frame(
          Metric = c(
            "Total Samples", "Death Events",
            "Event Rate", "Avg Age (days)",
            "Avg Follow-up (days)",
            "Min Follow-up", "Max Follow-up",
            "Selected Cohort"
          ),
          Value = c(
            as.character(n_samples),
            as.character(n_events),
            rate,
            as.character(avg_age),
            as.character(avg_fu),
            as.character(min_fu),
            as.character(max_fu),
            ct
          )
        )
      },
      striped = TRUE,
      hover = TRUE,
      width = "100%",
      align = "lr"
    )

    # ── KM plot (static image, full-width) ──────────
    output$km_plot <- renderImage(
      {
        km_path <- paths$km_plot
        validate(need(
          file.exists(km_path),
          "Kaplan-Meier plot not found."
        ))
        list(
          src = normalizePath(km_path),
          contentType = "image/png",
          width = "100%",
          height = "100%",
          style = "object-fit: contain;",
          alt = "Kaplan-Meier Survival Curves"
        )
      },
      deleteFile = FALSE
    )

    # Helper: filter + aggregate stages
    filtered_stage <- reactive({
      df <- stage_data()
      validate(need(
        nrow(df) > 0, "No stage data."
      ))
      ct <- active_cancer()
      if (ct != "All" &&
        "cancer_type" %in% names(df)) { # nolint: indentation_linter.
        df <- df[df$cancer_type == ct, ]
      } else {
        # When "All", aggregate across cancer types
        df <- df %>% # nolint
          dplyr::group_by(
            .data[["pathologic_stage"]]
          ) %>% # nolint
          dplyr::summarise(
            n_patients = sum(
              .data[["n_patients"]],
              na.rm = TRUE
            ),
            n_events = sum(
              .data[["n_events"]],
              na.rm = TRUE
            ),
            .groups = "drop"
          ) %>% # nolint
          dplyr::mutate(
            event_rate_pct = ifelse(
              .data[["n_patients"]] > 0,
              .data[["n_events"]] /
                .data[["n_patients"]] * 100,
              0
            )
          )
      }
      df
    })

    # ── Event rate by stage (horizontal bars) ───────
    output$stage_plot <- renderPlotly({
      df <- filtered_stage()
      validate(need(
        all(c("event_rate_pct", "pathologic_stage") %in%
          names(df)), # nolint
        "Required columns not found."
      ))
      ct <- active_cancer()
      df <- df[order(df$event_rate_pct), ]
      df$pathologic_stage <- factor(
        df$pathologic_stage,
        levels = df$pathologic_stage
      )

      p <- ggplot(
        df,
        aes(
          x = .data[["pathologic_stage"]],
          y = .data[["event_rate_pct"]]
        )
      ) +
        geom_col(
          fill = "#6366f1", alpha = 0.85, width = 0.6
        ) +
        coord_flip() +
        labs(
          title = paste("Event Rate by Stage -", ct),
          x = NULL, y = "Event Rate (%)"
        ) +
        theme_minimal(base_size = 12) +
        theme(
          plot.background = element_rect(
            fill = "transparent", colour = NA
          ),
          panel.background = element_rect(
            fill = "transparent", colour = NA
          ),
          text = element_text(color = "#cbd5e1"),
          axis.text = element_text(
            color = "#94a3b8", size = 10
          ),
          panel.grid.minor = element_blank(),
          plot.margin = margin(10, 15, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 50, l = 90, t = 50, r = 20
          )
        )
    })

    # ── Patients per stage (horizontal bars) ────────
    output$followup_plot <- renderPlotly({
      df <- filtered_stage()
      validate(need(
        all(c("n_patients", "pathologic_stage") %in%
          names(df)), # nolint
        "Required columns not found."
      ))
      ct <- active_cancer()
      df <- df[order(df$n_patients), ]
      df$pathologic_stage <- factor(
        df$pathologic_stage,
        levels = df$pathologic_stage
      )

      p <- ggplot(
        df,
        aes(
          x = .data[["pathologic_stage"]],
          y = .data[["n_patients"]]
        )
      ) +
        geom_col(
          fill = "#34d399", alpha = 0.85, width = 0.6
        ) +
        coord_flip() +
        labs(
          title = paste("Patients per Stage -", ct),
          x = NULL, y = "Number of Patients"
        ) +
        theme_minimal(base_size = 12) +
        theme(
          plot.background = element_rect(
            fill = "transparent", colour = NA
          ),
          panel.background = element_rect(
            fill = "transparent", colour = NA
          ),
          text = element_text(color = "#cbd5e1"),
          axis.text = element_text(
            color = "#94a3b8", size = 10
          ),
          panel.grid.minor = element_blank(),
          plot.margin = margin(10, 15, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 50, l = 90, t = 50, r = 20
          )
        )
    })

    # ── Samples per cancer type ─────────────────────
    output$demo_plot <- renderPlotly({
      df <- demo_data()
      validate(need(
        nrow(df) > 0,
        "No demographic data available."
      ))
      validate(need(
        all(c("cancer_type", "total") %in% names(df)),
        "Required columns not found."
      ))

      p <- ggplot(
        df,
        aes(
          x = .data[["cancer_type"]],
          y = .data[["total"]]
        )
      ) +
        geom_col(
          fill = "#818cf8", alpha = 0.85, width = 0.45
        ) +
        geom_text(
          aes(label = .data[["total"]]),
          vjust = -0.5,
          color = "#e2e8f0", size = 4
        ) +
        labs(
          title = "Samples per Cancer Type",
          x = NULL, y = "Count"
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
          axis.text = element_text(
            color = "#94a3b8", size = 12
          ),
          panel.grid.minor = element_blank(),
          plot.margin = margin(10, 10, 10, 10)
        )
      ggplotly(p, tooltip = c("x", "y")) |>
        plotly::layout(
          paper_bgcolor = "rgba(0,0,0,0)",
          plot_bgcolor = "rgba(0,0,0,0)",
          margin = list(
            b = 50, l = 60, t = 50, r = 20
          )
        )
    })
  })
}
