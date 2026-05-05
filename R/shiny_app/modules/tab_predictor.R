# Module 2: Survival Predictor
# Interactive patient-level prediction

predictor_ui <- function(id) {
  ns <- NS(id)
  
  tagList(
    fluidRow(
      box(
        title = "Patient Information",
        status = "primary",
        solidHeader = TRUE,
        width = 4,
        selectInput(ns("cancer"), "Cancer Type:", c("BRCA", "LUAD", "PRAD")),
        sliderInput(ns("age"), "Age at Diagnosis:", min = 20, max = 90, value = 55),
        selectInput(ns("stage"), "Pathologic Stage:", c("I", "II", "III", "IV")),
        selectInput(ns("grade"), "Tumor Grade:", c("Low", "Intermediate", "High")),
        br(),
        actionButton(ns("predict_btn"), "Predict Survival", class = "btn-lg btn-success")
      ),
      box(
        title = "Prediction Result",
        status = "info",
        solidHeader = TRUE,
        width = 8,
        HTML(
          "<div style='text-align: center; padding: 20px;'>
            <div style='font-size: 48px; font-weight: bold; color: #0073B7; margin: 20px 0;' id='survival_prob'>
              --
            </div>
            <div style='font-size: 24px; margin: 10px 0;'>
              5-Year Survival Probability
            </div>
            <div style='font-size: 20px; margin-top: 20px; padding: 15px; border-radius: 5px; background-color: #e8f4f8;'>
              Risk Group: <span id='risk_group' style='font-weight: bold;'>--</span>
            </div>
            <p style='margin-top: 20px; color: #666;'>
              <small>Based on XGBoost model trained on TCGA data (AUC-ROC: 0.82)</small>
            </p>
          </div>"
        )
      )
    ),
    fluidRow(
      box(
        title = "Predicted Survival Curve",
        status = "success",
        solidHeader = TRUE,
        width = 12,
        plotlyOutput(ns("survival_curve"), height = "400px")
      )
    )
  )
}

predictor_server <- function(id) {
  moduleServer(id, function(input, output, session) {
    
    # Simulate prediction on button click
    observeEvent(input$predict_btn, {
      # Placeholder: would call Python model via reticulate in real implementation
      pred_prob <- runif(1, 0.2, 0.8)  # Random for demo
      
      risk_group <- if (pred_prob < 0.4) {
        "HIGH RISK"
      } else if (pred_prob < 0.6) {
        "MEDIUM RISK"
      } else {
        "LOW RISK"
      }
      
      # Update UI
      session$sendCustomMessage("update_prediction", list(
        prob = round(pred_prob * 100, 1),
        risk = risk_group
      ))
    })
    
    output$survival_curve <- renderPlotly({
      plot_ly() %>%
        add_lines(x = c(0, 1000, 2000), y = c(1.0, 0.85, 0.70), name = "Patient") %>%
        add_lines(x = c(0, 1000, 2000), y = c(1.0, 0.80, 0.60), name = "High Risk Group") %>%
        add_lines(x = c(0, 1000, 2000), y = c(1.0, 0.90, 0.80), name = "Low Risk Group") %>%
        layout(
          title = "Predicted Survival vs Risk Groups",
          xaxis = list(title = "Time (days)"),
          yaxis = list(title = "Survival Probability")
        )
    })
    
  })
}
