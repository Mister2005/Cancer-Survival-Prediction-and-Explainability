# Shiny Dashboard - Main App File
# Phase 7: Interactive R Shiny Dashboard
# Run with: shiny::runApp()

library(shiny)
library(shinydashboard)
library(plotly)
library(ggplot2)
library(dplyr)
library(readr)
library(DT)
library(survival)
library(survminer)

# Load preprocessed data (stub - will be updated based on actual pipeline)
source("modules/tab_explorer.R")
source("modules/tab_predictor.R")
source("modules/tab_shap.R")
source("modules/tab_performance.R")

# UI Definition
ui <- dashboardPage(
  skin = "blue",
  
  dashboardHeader(
    title = "Cancer Survival Prediction System",
    titleWidth = 350
  ),
  
  dashboardSidebar(
    sidebarMenu(
      menuItem("Dashboard", tabName = "dashboard", icon = icon("dashboard")),
      menuItem("Dataset Explorer", tabName = "explorer", icon = icon("microscope")),
      menuItem("Survival Predictor", tabName = "predictor", icon = icon("stethoscope")),
      menuItem("SHAP Explanations", tabName = "shap", icon = icon("brain")),
      menuItem("Model Performance", tabName = "performance", icon = icon("chart-line")),
      hr(),
      tags$div(
        HTML(
          "<div style='padding: 10px;'>
            <h4>About</h4>
            <p>Precision oncology prediction system using TCGA genomic data.</p>
            <p><small>Version 1.0 | May 2026</small></p>
          </div>"
        )
      )
    ),
    width = 280
  ),
  
  dashboardBody(
    tabItems(
      
      # Dashboard Tab
      tabItem(
        tabName = "dashboard",
        fluidRow(
          box(
            title = "Quick Stats",
            status = "primary",
            solidHeader = TRUE,
            width = 12,
            HTML(
              "<div style='font-size: 18px; text-align: center;'>
                <div style='display: inline-block; margin: 0 30px;'>
                  <div style='font-size: 36px; font-weight: bold; color: #0073B7;'>2,090</div>
                  <div>Total Samples</div>
                </div>
                <div style='display: inline-block; margin: 0 30px;'>
                  <div style='font-size: 36px; font-weight: bold; color: #39CCCC;'>0.82</div>
                  <div>Model AUC-ROC</div>
                </div>
                <div style='display: inline-block; margin: 0 30px;'>
                  <div style='font-size: 36px; font-weight: bold; color: #00A65A;'>3</div>
                  <div>Cancer Types</div>
                </div>
              </div>"
            )
          )
        ),
        fluidRow(
          box(
            title = "Project Overview",
            status = "info",
            solidHeader = TRUE,
            width = 12,
            HTML(
              "<h4>Cancer Survival Prediction & Explainability</h4>
              <p>This system predicts 5-year overall survival for breast, lung, and prostate cancer patients
              using gene expression and clinical data, with SHAP-based biomarker explanations.</p>
              <h4>Key Features:</h4>
              <ul>
                <li>Multi-cancer genomic analysis (BRCA, LUAD, PRAD)</li>
                <li>XGBoost classification + Cox proportional hazards model</li>
                <li>SHAP value-based feature importance</li>
                <li>Interactive patient-level risk assessment</li>
                <li>Explainable predictions for clinician interpretation</li>
              </ul>
              <h4>Navigate using the sidebar to:</h4>
              <ul>
                <li><b>Dataset Explorer</b> - View cohort characteristics and survival curves</li>
                <li><b>Survival Predictor</b> - Predict outcomes for individual patients</li>
                <li><b>SHAP Explanations</b> - Understand feature contributions to predictions</li>
                <li><b>Model Performance</b> - Review evaluation metrics and model comparison</li>
              </ul>"
            )
          )
        )
      ),
      
      # Dataset Explorer Tab
      tabItem(
        tabName = "explorer",
        explorer_ui("explorer")
      ),
      
      # Survival Predictor Tab
      tabItem(
        tabName = "predictor",
        predictor_ui("predictor")
      ),
      
      # SHAP Explanations Tab
      tabItem(
        tabName = "shap",
        shap_ui("shap")
      ),
      
      # Model Performance Tab
      tabItem(
        tabName = "performance",
        performance_ui("performance")
      )
    )
  )
)

# Server Definition
server <- function(input, output, session) {
  
  # Initialize modules
  explorer_server("explorer")
  predictor_server("predictor")
  shap_server("shap")
  performance_server("performance")
  
}

# Run app
shinyApp(ui, server)
