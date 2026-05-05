# ============================================================
# Phase 4 (R): Survival Analysis - Cox PH + Kaplan-Meier
# ============================================================

library(tidyverse)
library(survival)
library(survminer)

# --- Configuration ---
project_root <- normalizePath(
  file.path(dirname(sys.frame(1)$ofile), ".."),
  mustWork = FALSE
)

# Fallback if script source detection fails
if (!dir.exists(file.path(project_root, "data"))) {
  project_root <- getwd()
}

data_path <- file.path(
  project_root, "data", "processed", "combined_dataset.csv"
)
output_dir <- file.path(project_root, "outputs", "figures")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

cat("=== Phase 4 (R): Survival Analysis ===\n\n")

# --- Load Data ---
if (!file.exists(data_path)) {
  stop(sprintf(
    "Data file not found: %s\nRun Phase 1 first.",
    data_path
  ))
}

df <- read_csv(data_path, col_types = cols())

# Rename T and E columns to avoid collision with R's TRUE symbol
df <- df |>
  rename(surv_time = `T`, surv_event = `E`)

cat(sprintf("Loaded %d samples\n", nrow(df)))

# --- Kaplan-Meier Curves by Cancer Type ---
cat("\n--- Kaplan-Meier Curves ---\n")

km_fit <- survfit(
  Surv(surv_time, surv_event) ~ cancer_type,
  data = df
)

km_plot <- ggsurvplot(
  km_fit,
  data = df,
  title = "Overall Survival by Cancer Type",
  xlab = "Time (days)",
  ylab = "Survival Probability",
  risk.table = TRUE,
  pval = TRUE,
  conf.int = TRUE,
  legend = "bottom",
  palette = c("#E41A1C", "#377EB8", "#4DAF4A")
)

ggsave(
  file.path(output_dir, "km_by_cancer_type.png"),
  plot = print(km_plot),
  width = 12, height = 8, dpi = 150
)
cat("  Saved: km_by_cancer_type.png\n")


# --- KM Curves by Stage (per cancer type) ---
stage_col <- "clinical_ajcc_pathologic_stage.diagnoses"
cancers <- unique(df$cancer_type)

for (cancer in cancers) {
  df_cancer <- df |>
    filter(
      cancer_type == cancer,
      !is.na(surv_time),
      !is.na(surv_event)
    )

  if (stage_col %in% names(df_cancer)) {
    df_cancer <- df_cancer |>
      mutate(
        stage = substr(.data[[stage_col]], 1, 10)
      ) |>
      filter(!is.na(stage), stage != "")
  } else {
    next
  }

  if (nrow(df_cancer) < 10) next

  km_stage <- survfit(
    Surv(surv_time, surv_event) ~ stage,
    data = df_cancer
  )

  stage_plot <- ggsurvplot(
    km_stage,
    data = df_cancer,
    title = sprintf(
      "%s - Kaplan-Meier by Pathologic Stage", cancer
    ),
    xlab = "Time (days)",
    ylab = "Survival Probability",
    pval = TRUE,
    legend = "bottom"
  )

  fname <- sprintf("km_%s_by_stage.png", tolower(cancer))
  ggsave(
    file.path(output_dir, fname),
    plot = print(stage_plot),
    width = 12, height = 8, dpi = 150
  )
  cat(sprintf("  Saved: %s\n", fname))
}


# --- Cox Proportional Hazards Model ---
cat("\n--- Cox PH Model ---\n")

# Identify numeric clinical features for Cox
cox_features <- c()

age_col <- "clinical_age_at_diagnosis.diagnoses"
if (age_col %in% names(df)) {
  df$age <- as.numeric(df[[age_col]])
  cox_features <- c(cox_features, "age")
}

if (stage_col %in% names(df)) {
  df$stage <- as.factor(df[[stage_col]])
  cox_features <- c(cox_features, "stage")
}

# Add top 10 differentially expressed genes
gene_cols <- names(df)[grepl("^expr_", names(df))]
if (length(gene_cols) > 0) {
  gene_vars <- sapply(
    df[, gene_cols], var,
    na.rm = TRUE
  )
  n_top <- min(10, length(gene_cols))
  top_10_genes <- names(sort(
    gene_vars,
    decreasing = TRUE
  ))[seq_len(n_top)]
  cox_features <- c(cox_features, top_10_genes)
}

cat(sprintf(
  "Cox features: %s\n",
  paste(cox_features, collapse = ", ")
))

# Fit multivariate Cox model
cox_df <- df |>
  select(surv_time, surv_event, all_of(cox_features)) |>
  drop_na()

if (nrow(cox_df) > 20 && length(cox_features) > 0) {
  cox_formula <- as.formula(
    paste(
      "Surv(surv_time, surv_event) ~",
      paste(cox_features, collapse = " + ")
    )
  )

  cox_model <- coxph(cox_formula, data = cox_df)

  cat("\n--- Cox Model Summary ---\n")
  print(summary(cox_model))

  # Concordance index
  c_index <- summary(cox_model)$concordance[[1]]
  cat(sprintf("\nConcordance Index (C-index): %.4f\n", c_index))

  # Test proportional hazards assumption
  cat("\n--- Schoenfeld Residuals Test ---\n")
  ph_test <- tryCatch(
    cox.zph(cox_model),
    error = function(e) {
      cat("PH test failed:", conditionMessage(e), "\n")
      NULL
    }
  )
  if (!is.null(ph_test)) {
    print(ph_test)
  }

  # Forest plot of hazard ratios
  forest_plot <- ggforest(
    cox_model,
    data = cox_df,
    main = "Cox PH - Hazard Ratios (Forest Plot)"
  )

  ggsave(
    file.path(output_dir, "cox_forest_plot.png"),
    plot = forest_plot,
    width = 14, height = 10, dpi = 150
  )
  cat("  Saved: cox_forest_plot.png\n")
} else {
  cat("Insufficient data for Cox model\n")
}


# --- Per-Cancer Cox Models ---
cat("\n--- Per-Cancer Cox Models ---\n")

cox_results <- tibble(
  cancer_type = character(),
  c_index = numeric(),
  n_samples = integer(),
  n_events = integer()
)

for (cancer in cancers) {
  df_cancer <- df |>
    filter(cancer_type == cancer) |>
    select(
      surv_time, surv_event,
      any_of(cox_features)
    ) |>
    drop_na()

  if (nrow(df_cancer) < 20) {
    cat(sprintf(
      "  %s: skipped (n=%d too small)\n",
      cancer, nrow(df_cancer)
    ))
    next
  }

  cancer_cox <- tryCatch(
    {
      coxph(cox_formula, data = df_cancer)
    },
    error = function(e) NULL
  )

  if (!is.null(cancer_cox)) {
    ci <- summary(cancer_cox)$concordance[[1]]
    cox_results <- cox_results |>
      add_row(
        cancer_type = cancer,
        c_index = ci,
        n_samples = nrow(df_cancer),
        n_events = sum(df_cancer$surv_event)
      )
    cat(sprintf(
      "  %s: C-index=%.4f (n=%d, events=%d)\n",
      cancer, ci,
      nrow(df_cancer),
      sum(df_cancer$surv_event)
    ))
  }
}

# Save metrics
metrics_path <- file.path(
  project_root, "outputs", "cox_model_metrics_r.csv"
)
write_csv(cox_results, metrics_path)
cat(sprintf("\nSaved metrics to: %s\n", metrics_path))

cat("\n=== Phase 4 (R) Complete ===\n")
