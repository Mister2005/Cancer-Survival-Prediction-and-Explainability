# ──────────────────────────────────────────────────────
# Causal Treatment & Counterfactual Simulator Module
# ──────────────────────────────────────────────────────

library(shiny)
library(shinydashboard)
library(ggplot2)
library(dplyr)
library(DT)
library(jsonlite)

treatment_ui <- function(id) {
  ns <- NS(id)
  fluidPage(
    fluidRow(
      box(
        title = "Precision Oncology Treatment Effects",
        status = "primary",
        solidHeader = TRUE,
        width = 12,
        p("This dashboard displays the estimated Individual Treatment Effects (ITE) derived from the Causal T-Learner. It compares the simulated 5-year survival probabilities for patients receiving targeted pharmaceutical therapy versus control."),
        fluidRow(
          valueBoxOutput(ns("ate_box"), width = 3),
          valueBoxOutput(ns("max_benefit_box"), width = 3),
          valueBoxOutput(ns("positive_effect_box"), width = 3),
          valueBoxOutput(ns("negative_effect_box"), width = 3)
        )
      )
    ),
    fluidRow(
      box(
        title = "Patient Counterfactual Scenarios (What-If Analysis)",
        status = "info",
        solidHeader = TRUE,
        width = 12,
        p("Explore how different targeted pathway perturbations (e.g., specific biological inhibitors or inducers) combined with pharmaceutical therapy might affect an individual patient's survival probability."),
        selectInput(ns("patient_select"), "Select Patient ID:", choices = NULL),
        DTOutput(ns("cf_table"))
      )
    ),
    fluidRow(
      box(
        title = "Individual Treatment Effects (ITE) Distribution",
        status = "warning",
        solidHeader = TRUE,
        width = 12,
        plotOutput(ns("ite_plot"), height = "400px")
      )
    )
  )
}

treatment_server <- function(id, app_paths) {
  moduleServer(id, function(input, output, session) {
    
    # Reactive readers
    causal_df <- reactiveFileReader(
      10000, session,
      app_paths$causal_effects,
      read_optional_csv
    )
    
    cf_df <- reactiveFileReader(
      10000, session,
      app_paths$counterfactuals,
      read_optional_csv
    )
    
    summary_data <- reactiveFileReader(
      10000, session,
      app_paths$causal_summary,
      function(path) {
        if(file.exists(path)) {
          fromJSON(path)
        } else {
          list()
        }
      }
    )

    # Populate ValueBoxes
    output$ate_box <- renderValueBox({
      s <- summary_data()
      val <- if (!is.null(s$ATE)) sprintf("%+.2f%%", s$ATE * 100) else "--"
      valueBox(val, "Avg Treatment Effect (ATE)", icon = icon("chart-bar"), color = "teal")
    })
    
    output$max_benefit_box <- renderValueBox({
      s <- summary_data()
      val <- if (!is.null(s$Max_Benefit)) sprintf("+%.2f%%", s$Max_Benefit * 100) else "--"
      valueBox(val, "Max Simulated Benefit", icon = icon("arrow-up"), color = "green")
    })
    
    output$positive_effect_box <- renderValueBox({
      s <- summary_data()
      val <- if (!is.null(s$Positive_Effect_Count)) s$Positive_Effect_Count else "--"
      valueBox(val, "Patients Benefiting", icon = icon("user-check"), color = "light-blue")
    })
    
    output$negative_effect_box <- renderValueBox({
      s <- summary_data()
      val <- if (!is.null(s$Negative_Effect_Count)) s$Negative_Effect_Count else "--"
      valueBox(val, "Patients Harmed", icon = icon("user-times"), color = "red")
    })

    # Update patient select dropdown
    observe({
      df <- cf_df()
      if (nrow(df) > 0) {
        updateSelectInput(session, "patient_select", choices = unique(df$Patient_ID))
      }
    })

    # Render Counterfactuals Table
    output$cf_table <- renderDT({
      df <- cf_df()
      req(input$patient_select)
      
      if (nrow(df) > 0) {
        patient_data <- df %>% filter(Patient_ID == input$patient_select)
        
        # Format for display
        display_df <- patient_data %>%
          select(scenario, perturbed_feature, perturbation_type, treatment, survival_probability, probability_change) %>%
          rename(
            `Scenario` = scenario,
            `Perturbed Feature` = perturbed_feature,
            `Perturbation` = perturbation_type,
            `Pharmaceutical Treatment` = treatment,
            `Survival Prob` = survival_probability,
            `Prob Change` = probability_change
          ) %>%
          mutate(
            `Survival Prob` = sprintf("%.2f%%", `Survival Prob` * 100),
            `Prob Change` = sprintf("%+.2f%%", `Prob Change` * 100)
          )
          
        datatable(display_df, options = list(pageLength = 10, dom = 't', scrollX = TRUE), rownames = FALSE) %>%
          formatStyle(
            'Prob Change',
            color = styleInterval(c(-0.001, 0.001), c('red', 'gray', 'green'))
          )
      }
    })
    
    # Render ITE Distribution Plot
    output$ite_plot <- renderPlot({
      df <- causal_df()
      req(nrow(df) > 0)
      
      ggplot(df, aes(x = Individual_Treatment_Effect)) +
        geom_histogram(bins = 30, fill = "#818cf8", color = "white", alpha = 0.8) +
        geom_vline(xintercept = 0, linetype = "dashed", color = "#ef4444", size = 1) +
        theme_minimal() +
        labs(
          x = "Individual Treatment Effect (Change in 5-Yr Survival Probability)",
          y = "Number of Patients",
          title = "Distribution of Treatment Effects Across Cohort"
        ) +
        theme(
          plot.title = element_text(size = 14, face = "bold", color = "#e2e8f0"),
          axis.text = element_text(color = "#cbd5e1"),
          axis.title = element_text(color = "#e2e8f0"),
          panel.grid.major = element_line(color = "rgba(148,163,184,0.1)"),
          panel.grid.minor = element_blank(),
          plot.background = element_rect(fill = "#1e293b", color = NA),
          panel.background = element_rect(fill = "#1e293b", color = NA)
        )
    })
  })
}
