# ==============================================================================
# MoMA Artwork Acquisition Pattern Analysis (Portfolio Version)
# Core Models: Baseline OLS, Expanded OLS, Baseline Logistic, Random Forest
# ==============================================================================

# 0. Load Required Packages
library(data.table)
library(moments)
library(pROC)
library(ranger)
library(FNN)

# 1. Load Data 
moma_raw <- fread("Artworks.csv", encoding = "UTF-8")

# ------------------------------------------------------------------------------
# Step 1: Feature Engineering & Cohort Filtering
# ------------------------------------------------------------------------------
# Extract 4-digit creation year and accession year
moma_raw$ArtworkYear   <- as.numeric(gsub(".*([0-9]{4}).*", "\\1", moma_raw$Date))
moma_raw$AccessionYear <- as.numeric(substr(moma_raw$DateAcquired, 1, 4))

# Target variables: continuous lag (years), log-transformed lag, and binary Rapid01 (<= 5 yrs)
moma_raw$Acquisition_Lag <- moma_raw$AccessionYear - moma_raw$ArtworkYear
moma_raw$Rapid01         <- ifelse(moma_raw$Acquisition_Lag <= 5, 1, 0)
moma_raw$log_Lag         <- log1p(moma_raw$Acquisition_Lag)

setnames(moma_raw, old = c("Height (cm)", "Width (cm)"), new = c("Height", "Width"), skip_absent = TRUE)

# Filter to single-author works with valid lag and dimensions
is_single_author <- !is.na(moma_raw$ConstituentID) & !grepl(",", as.character(moma_raw$ConstituentID))

moma_main <- moma_raw[is_single_author &
                        !is.na(moma_raw$Acquisition_Lag) &
                        moma_raw$Acquisition_Lag >= 0 & !is.na(moma_raw$Height) &
                        !is.na(moma_raw$Width), ]

cat("Final single-author cohort size:", nrow(moma_main), "records\n\n")

# ------------------------------------------------------------------------------
# Step 2: Exploratory Summary & Key Plots
# ------------------------------------------------------------------------------
rapid_counts      <- table(moma_main$Rapid01)
rapid_proportions <- prop.table(rapid_counts) * 100

par(mfrow = c(1, 2), mar = c(5, 4.5, 4, 1.5))

hist(moma_main$Acquisition_Lag, breaks = 60, xlim = c(0, 100), col = "darkblue",
     main = "Acquisition Lag Distribution (0-5 yr Peak)",
     xlab = "Acquisition Lag (Years)", ylab = "Artwork Count")
abline(v = 5, col = "red", lwd = 2.5, lty = 1)
abline(v = median(moma_main$Acquisition_Lag), col = "orange", lwd = 2, lty = 2)
legend("topright", legend = c("Threshold (5 yrs)", "Median (17 yrs)"),
       col = c("red", "orange"), lty = c(1, 2), lwd = 2, bty = "n")

bar_pos <- barplot(rapid_proportions,
                   names.arg = c("Archiving\n(> 5 yrs)", "Rapid\n(0-5 yrs)"),
                   col = c("pink", "purple"), ylim = c(0, 100),
                   main = "Target Proportion (Rapid01)", ylab = "Proportion (%)")
text(x = bar_pos, y = rapid_proportions + 5,
     labels = paste0(round(rapid_proportions, 1), "%"), font = 2)

par(mfrow = c(1, 1))

# ------------------------------------------------------------------------------
# Step 3: 80/20 Train-Test Split & Top-30 Medium Encoding
# ------------------------------------------------------------------------------
set.seed(7406)
moma_main$Department <- as.factor(moma_main$Department)

total_n   <- nrow(moma_main)
train_idx <- sample(1:total_n, size = floor(0.80 * total_n), replace = FALSE)

train_data <- moma_main[train_idx, ]
test_data  <- moma_main[-train_idx, ]

# Clean Medium text and select top 30 categories using training data only (prevent leakage)
clean_medium_text <- function(med_vector) {
  cleaned <- trimws(tolower(as.character(med_vector)))
  cleaned[is.na(cleaned) | cleaned == ""] <- "unknown"
  return(cleaned)
}

train_med_clean <- clean_medium_text(train_data$Medium)
test_med_clean  <- clean_medium_text(test_data$Medium)
top30_med       <- names(sort(table(train_med_clean), decreasing = TRUE))[1:30]

train_data$Medium_Top <- factor(ifelse(train_med_clean %in% top30_med, train_med_clean, "other_medium"))
test_data$Medium_Top  <- factor(ifelse(test_med_clean  %in% top30_med, test_med_clean,  "other_medium"),
                                levels = levels(train_data$Medium_Top))

y_train_lag <- train_data$log_Lag
y_test_lag  <- test_data$log_Lag

cat(sprintf("Train size: %d | Test size: %d\n\n", nrow(train_data), nrow(test_data)))

# ------------------------------------------------------------------------------
# Step 4: RQ1 — Continuous Acquisition Lag Prediction (OLS)
# ------------------------------------------------------------------------------
# (0) Mean-only Baseline
rmse_mean <- sqrt(mean((y_test_lag - mean(y_train_lag))^2))

# (1) Baseline OLS (9 features)
ols_base      <- lm(log_Lag ~ Department + Height + Width + ArtworkYear, data = train_data)
pred_ols_base <- predict(ols_base, newdata = test_data)
rmse_ols_base <- sqrt(mean((y_test_lag - pred_ols_base)^2))

# (2) Expanded OLS (39 features: adds top 30 Medium indicators)
ols_exp      <- lm(log_Lag ~ Department + Medium_Top + Height + Width + ArtworkYear, data = train_data)
pred_ols_exp <- predict(ols_exp, newdata = test_data)
rmse_ols_exp <- sqrt(mean((y_test_lag - pred_ols_exp)^2))

rq1_results <- data.frame(
  Model     = c("Mean Baseline", "Baseline OLS (9 features)", "Expanded OLS (39 features)"),
  Test_RMSE = round(c(rmse_mean, rmse_ols_base, rmse_ols_exp), 4)
)
rq1_results$Improvement_vs_Mean_Pct <- round((1 - rq1_results$Test_RMSE / rmse_mean) * 100, 2)

cat("=== [RQ1] Acquisition Lag Prediction (Log-Scale RMSE) ===\n")
print(rq1_results)
cat("\n")

# -------------------------------------------------------------------------------------
# Step 5: RQ2 — Rapid Acquisition Classification (Logistic vs. k-NN vs. Random Forest)
# -------------------------------------------------------------------------------------
evaluate_rq2 <- function(actual, prob, threshold = 0.50) {
  pred <- ifelse(prob >= threshold, 1, 0)
  tp   <- sum(actual == 1 & pred == 1)
  fp   <- sum(actual == 0 & pred == 1)
  fn   <- sum(actual == 1 & pred == 0)
  
  prec <- ifelse(tp + fp == 0, 0, tp / (tp + fp))
  rec  <- ifelse(tp + fn == 0, 0, tp / (tp + fn))
  f1   <- ifelse(prec + rec == 0, 0, 2 * prec * rec / (prec + rec))
  auc  <- as.numeric(auc(roc(actual, prob, levels = c(0, 1), direction = "<", quiet = TRUE)))
  
  return(c(Accuracy = mean(actual == pred), ROC_AUC = auc, Precision = prec, Recall = rec, F1 = f1))
}

# (1) Baseline Logistic Regression (9 features) 
logit_base      <- glm(Rapid01 ~ Department + Height + Width + ArtworkYear,
                       data = train_data, family = binomial(link = "logit"))
prob_base_logit <- predict(logit_base, newdata = test_data, type = "response")

# (2) Expanded Logistic Regression (39 features)
formula_exp    <- Rapid01 ~ Department + Medium_Top + Height + Width + ArtworkYear
logit_exp      <- glm(formula_exp, data = train_data, family = binomial(link = "logit"))
prob_exp_logit <- predict(logit_exp, newdata = test_data, type = "response")

# For k-NN 및 Random Forest
x_train_raw <- model.matrix(formula_exp, data = train_data)[, -1]
x_test_raw  <- model.matrix(formula_exp, data = test_data)[, -1]

# (3) k-Nearest Neighbors (k = 25, 39 standardized features)
# Scale train and test using training mean/SD to prevent data leakage
x_train_scaled <- scale(x_train_raw)
x_test_scaled  <- scale(x_test_raw,
                        center = attr(x_train_scaled, "scaled:center"),
                        scale  = attr(x_train_scaled, "scaled:scale"))

knn_model <- FNN::knn(train = x_train_scaled,
                      test  = x_test_scaled,
                      cl    = factor(train_data$Rapid01),
                      k     = 25,
                      prob  = TRUE)

# Convert to predicted probability for class "1"
knn_pred_class <- as.character(knn_model)
knn_win_prob   <- attr(knn_model, "prob")
prob_knn       <- ifelse(knn_pred_class == "1", knn_win_prob, 1 - knn_win_prob)

# (4) Random Forest (39 features, 300 trees) 
rf_model <- ranger(x = x_train_raw, y = factor(train_data$Rapid01),
                   num.trees = 300, probability = TRUE, seed = 2026)
prob_rf  <- predict(rf_model, data = x_test_raw)$predictions[, "1"]

# Compare RQ2 Metrics 
rq2_results <- rbind(
  "Baseline Logistic (9 features)"  = evaluate_rq2(test_data$Rapid01, prob_base_logit),
  "Expanded Logistic (39 features)" = evaluate_rq2(test_data$Rapid01, prob_exp_logit),
  "k-NN (k = 25, 39 features)"      = evaluate_rq2(test_data$Rapid01, prob_knn),
  "Random Forest (300 trees, 39)"   = evaluate_rq2(test_data$Rapid01, prob_rf)
)

cat("\n=== [RQ2] Final Classification Model Comparison ===\n")
print(round(as.data.frame(rq2_results), 4))

fwrite(moma_main, "moma_main_for_tableau.csv")


