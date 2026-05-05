# Module 3: SHAP Explanations
# Interactive SHAP value visualizations

shap_ui <- function(id) {
  ns <- NS(id)
  
  tagList(
    fluidRow(
      box(
        title = "Sample Selection",
        status = "primary",
        solidHeader = TRUE,
        width = 3,
        sliderInput(ns("sample_id"), "Sample ID:", min = 1, max = 418, value = 1),
        selectInput(ns("cancer_type"), "Filter by Cancer:", c("All", "BRCA", "LUAD", "PRAD")),
        actionButton(ns("load_btn"), "Load", class = "btn-primary")
      ),
      box(
        title = "Prediction Summary",
        status = "info",
        solidHeader = TRUE,
        width = 9,
        HTML(
          "<div>
            <div><b>Predicted Survival Probability:</b> <span id='shap_pred' style='font-size: 20px; font-weight: bold;'>--</span></div>
            <div><b>Risk Group:</b> <span id='shap_risk' style='font-size: 18px;'>--</span></div>
            <div><b>Sample:</b> TCGA sample ID <span id='shap_sample'>--</span></div>
          </div>"
        )
      )
    ),
    fluidRow(
      box(
        title = "SHAP Waterfall - Top Contributors",
        status = "success",
        solidHeader = TRUE,
        width = 6,
        plotlyOutput(ns("waterfall"), height = "400px")
      ),
      box(
        title = "Feature Explanation",
        status = "success",
        solidHeader = TRUE,
        width = 6,
        htmlOutput(ns("explanation_text"))
      )
    ),
    fluidRow(
      box(
        title = "Global Feature Importance (SHAP)",
        status = "warning",
        solidHeader = TRUE,
        width = 12,
        plotlyOutput(ns("global_shap"), height = "400px")
      )
    )
  )
}

shap_server <- function(id) {
  moduleServer(id, function(input, output, session) {
    
    output$waterfall <- renderPlotly({
      plot_ly() %>%
        add_bars(
          x = c("TP53", "MYC", "Stage III", "Age 60", "Base"),
          y = c(-0.4, -0.2, -0.15, -0.1, 0.6),
          marker = list(color = c("red", "red", "red", "red", "blue")),
          name = "SHAP Contribution"
        ) %>%
        layout(
          title = "SHAP Waterfall - Feature Contributions",
          xaxis = list(title = "Feature"),
          yaxis = list(title = "SHAP Value")
        )
    })
    
    output$explanation_text <- renderUI({
      HTML(
        "<div style='line-height: 1.8;'>
          <h4>Interpretation:</h4>
          <p><b>This patient has a high risk of not surviving 5 years</b> (predicted: 32% survival)</p>
          <h4>Key Risk Factors:</h4>
          <ul>
            <li><b>High TP53 expression:</b> Associated with tumor aggressiveness and poor outcomes</li>
            <li><b>High MYC expression:</b> Indicates rapid cell proliferation</li>
            <li><b>Stage III tumor:</b> Advanced local disease</li>
            <li><b>Age 60:</b> Older age slightly increases mortality risk</li>
          </ul>
          <h4>Clinical Recommendations:</h4>
          <ul>
            <li>Consider aggressive/targeted therapy given molecular profile</li>
            <li>More frequent monitoring recommended</li>
            <li>Evaluate clinical trial eligibility</li>
          </ul>
        </div>"
      )
    })
    
    output$global_shap <- renderPlotly({
      plot_ly() %>%
        add_bars(
          x = c(0.45, 0.38, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15),
          y = c("TP53", "MYC", "Stage", "Age", "Grade", "BRCA1", "EGFR", "KI67"),
          orientation = "h",
          marker = list(color = "steelblue")
        ) %>%
        layout(
          title = "Global SHAP Feature Importance",
          xaxis = list(title = "Mean |SHAP| Value"),
          yaxis = list(title = "Feature", categoryorder = "total ascending")
        )
    })
    
  })
}
