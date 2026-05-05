# Module 1: Dataset Explorer
# Display cohort characteristics and survival curves

explorer_ui <- function(id) {
  ns <- NS(id)
  
  tagList(
    fluidRow(
      box(
        title = "Cohort Selection",
        status = "primary",
        solidHeader = TRUE,
        width = 3,
        selectInput(
          ns("cancer_type"),
          "Cancer Type:",
          choices = c("All", "BRCA", "LUAD", "PRAD"),
          selected = "All"
        ),
        actionButton(ns("update_btn"), "Update", class = "btn-primary")
      ),
      box(
        title = "Cohort Summary",
        status = "info",
        solidHeader = TRUE,
        width = 9,
        tableOutput(ns("cohort_table"))
      )
    ),
    fluidRow(
      box(
        title = "Kaplan-Meier Survival Curves",
        status = "success",
        solidHeader = TRUE,
        width = 6,
        plotlyOutput(ns("km_plot"), height = "500px")
      ),
      box(
        title = "Survival by Stage",
        status = "success",
        solidHeader = TRUE,
        width = 6,
        plotlyOutput(ns("stage_plot"), height = "500px")
      )
    ),
    fluidRow(
      box(
        title = "Gene Expression Heatmap (Top 30)",
        status = "warning",
        solidHeader = TRUE,
        width = 12,
        plotOutput(ns("heatmap"), height = "400px")
      )
    )
  )
}

explorer_server <- function(id) {
  moduleServer(id, function(input, output, session) {
    
    # Placeholder for cohort summary table
    output$cohort_table <- renderTable({
      data.frame(
        Metric = c("Total Samples", "Death Events", "Event Rate", "Median Follow-up (days)"),
        Value = c("2090", "520", "24.9%", "1543")
      )
    }, striped = TRUE)
    
    # Placeholder for KM plot
    output$km_plot <- renderPlotly({
      plot_ly() %>%
        add_lines(x = c(0, 1000, 2000), y = c(1.0, 0.85, 0.75), name = "All Patients") %>%
        layout(
          title = "Kaplan-Meier Curve",
          xaxis = list(title = "Time (days)"),
          yaxis = list(title = "Survival Probability")
        )
    })
    
    # Placeholder for stage plot
    output$stage_plot <- renderPlotly({
      plot_ly() %>%
        add_bars(x = c("I", "II", "III", "IV"), y = c(0.92, 0.85, 0.65, 0.30), name = "Survival Rate") %>%
        layout(
          title = "Survival Rate by Stage",
          xaxis = list(title = "Pathologic Stage"),
          yaxis = list(title = "5-Year Survival Rate")
        )
    })
    
    # Placeholder for heatmap
    output$heatmap <- renderPlot({
      plot(1, main = "Gene Expression Heatmap (placeholder)")
    })
    
  })
}
