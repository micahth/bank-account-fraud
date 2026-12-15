library(readxl)
library(randomForest)
library(rpart)
library(class)
library(pROC)
library(ggplot2)

set.seed(123)

data <- as.data.frame(read_excel(
  "data with eliminated variables for working with.xlsx"
))
dir.create("outputs", showWarnings = FALSE)

data$fraud_bool <- factor(
  as.integer(as.character(data$fraud_bool)),
  levels = c(0, 1),
  labels = c("good", "potential_fraud")
)
stopifnot(!anyNA(data$fraud_bool), all(data$month %in% 0:7))

data$session_length_in_minutes[
  data$session_length_in_minutes < 0
] <- NA_real_
training_months <- data$month <= 5
validation_months <- data$month == 6
test_months <- data$month == 7

stopifnot(
  all(training_months | validation_months | test_months),
  any(training_months),
  any(validation_months),
  any(test_months)
)

train_data <- data[training_months, , drop = FALSE]
val_data <- data[validation_months, , drop = FALSE]
test_data <- data[test_months, , drop = FALSE]

median_session <- median(train_data$session_length_in_minutes, na.rm = TRUE)
for (split_name in c("train_data", "val_data", "test_data")) {
  split_data <- get(split_name)
  split_data$session_length_in_minutes[
    is.na(split_data$session_length_in_minutes)
  ] <- median_session
  assign(split_name, split_data)
}

# `month` defines the chronological split, so it is not used as a predictor:
# the test month (7) never appears in training.
feature_names <- setdiff(names(data), c("fraud_bool", "month"))
factor_features <- c(
  "payment_type", "employment_status", "housing_status",
  "foreign_request", "source"
)
for (feature in factor_features) {
  all_levels <- sort(unique(as.character(train_data[[feature]])))
  for (split_name in c("train_data", "val_data", "test_data")) {
    split_data <- get(split_name)
    split_data[[feature]] <- factor(
      as.character(split_data[[feature]]),
      levels = all_levels
    )
    assign(split_name, split_data)
  }
}

stopifnot(
  !anyNA(train_data[, feature_names]),
  !anyNA(val_data[, feature_names]),
  !anyNA(test_data[, feature_names])
)

cat("Rows by chronological split:\n")
print(data.frame(
  Split = c("Training (months 0-5)", "Validation (month 6)", "Test (month 7)"),
  Rows = c(nrow(train_data), nrow(val_data), nrow(test_data)),
  Fraud = c(
    sum(train_data$fraud_bool == "potential_fraud"),
    sum(val_data$fraud_bool == "potential_fraud"),
    sum(test_data$fraud_bool == "potential_fraud")
  ),
  SampleFraudRate = c(
    mean(train_data$fraud_bool == "potential_fraud"),
    mean(val_data$fraud_bool == "potential_fraud"),
    mean(test_data$fraud_bool == "potential_fraud")
  )
))

source_prevalence <- 0.011029
missed_fraud_cost <- 10
false_alarm_cost <- 1

adjust_prevalence <- function(probability, sample_rate, target_rate) {
  prior_odds_ratio <- (target_rate / (1 - target_rate)) /
    (sample_rate / (1 - sample_rate))
  probability * prior_odds_ratio /
    (1 - probability + probability * prior_odds_ratio)
}

choose_cost_threshold <- function(truth, probability) {
  is_fraud <- truth == "potential_fraud"
  thresholds <- sort(unique(c(Inf, 0, probability, 1)), decreasing = TRUE)
  costs <- vapply(thresholds, function(threshold) {
    alert <- probability >= threshold
    false_negative_rate <- mean(!alert[is_fraud])
    false_positive_rate <- mean(alert[!is_fraud])
    missed_fraud_cost * source_prevalence * false_negative_rate +
      false_alarm_cost * (1 - source_prevalence) * false_positive_rate
  }, numeric(1))
  thresholds[which.min(costs)]
}

pr_auc_at_prevalence <- function(truth, probability, target_rate) {
  is_fraud <- truth == "potential_fraud"
  thresholds <- sort(unique(probability), decreasing = TRUE)
  recall <- vapply(thresholds, function(threshold) {
    mean(probability[is_fraud] >= threshold)
  }, numeric(1))
  false_positive_rate <- vapply(thresholds, function(threshold) {
    mean(probability[!is_fraud] >= threshold)
  }, numeric(1))
  true_positive_weight <- recall * target_rate
  false_positive_weight <- false_positive_rate * (1 - target_rate)
  precision <- true_positive_weight /
    (true_positive_weight + false_positive_weight)
  sum(diff(c(0, recall)) * precision)
}

evaluate_model <- function(name, truth, sample_probability, threshold) {
  adjusted_probability <- adjust_prevalence(
    sample_probability,
    sample_rate = mean(train_data$fraud_bool == "potential_fraud"),
    target_rate = source_prevalence
  )
  alert <- adjusted_probability >= threshold
  is_fraud <- truth == "potential_fraud"
  tp <- sum(alert & is_fraud)
  fp <- sum(alert & !is_fraud)
  fn <- sum(!alert & is_fraud)
  tn <- sum(!alert & !is_fraud)
  roc_auc <- as.numeric(pROC::auc(pROC::roc(
    response = truth,
    predictor = adjusted_probability,
    levels = c("good", "potential_fraud"),
    direction = "<",
    quiet = TRUE
  )))
  data.frame(
    Model = name,
    Threshold = threshold,
    ROC_AUC = roc_auc,
    PR_AUC_at_1_1pct = pr_auc_at_prevalence(
      truth, adjusted_probability, source_prevalence
    ),
    Accuracy_test_sample = mean(alert == is_fraud),
    Precision_test_sample = if (tp + fp == 0) NA_real_ else tp / (tp + fp),
    Precision_at_1_1pct = {
      tpr <- mean(alert[is_fraud])
      fpr <- mean(alert[!is_fraud])
      tp_weight <- tpr * source_prevalence
      fp_weight <- fpr * (1 - source_prevalence)
      if (tp_weight + fp_weight == 0) NA_real_ else tp_weight / (tp_weight + fp_weight)
    },
    Recall = mean(alert[is_fraud]),
    Specificity = mean(!alert[!is_fraud]),
    TP = tp,
    FP = fp,
    FN = fn,
    TN = tn,
    stringsAsFactors = FALSE
  )
}

model_formula <- stats::reformulate(feature_names, response = "fraud_bool")

tree_full <- rpart::rpart(
  model_formula,
  data = train_data,
  method = "class",
  control = rpart::rpart.control(cp = 0.0005, xval = 0, minsplit = 40)
)
tree_cp <- unique(tree_full$cptable[, "CP"])
tree_validation_auc <- vapply(tree_cp, function(cp) {
  tree <- rpart::prune(tree_full, cp = cp)
  probability <- predict(tree, newdata = val_data, type = "prob")[
    , "potential_fraud"
  ]
  as.numeric(pROC::auc(pROC::roc(
    val_data$fraud_bool,
    probability,
    levels = c("good", "potential_fraud"),
    direction = "<",
    quiet = TRUE
  )))
}, numeric(1))
best_tree_cp <- tree_cp[which.max(tree_validation_auc)]
best_tree <- rpart::prune(tree_full, cp = best_tree_cp)
tree_val_probability <- adjust_prevalence(
  predict(best_tree, newdata = val_data, type = "prob")[, "potential_fraud"],
  mean(train_data$fraud_bool == "potential_fraud"),
  source_prevalence
)
tree_threshold <- choose_cost_threshold(
  val_data$fraud_bool,
  tree_val_probability
)
tree_test_probability <- predict(
  best_tree,
  newdata = test_data,
  type = "prob"
)[, "potential_fraud"]

ntree_grid <- c(500, 600, 700, 800, 900, 1000)
rf_validation_auc <- numeric(length(ntree_grid))
best_rf <- NULL
best_rf_index <- 0L
for (i in seq_along(ntree_grid)) {
  set.seed(123 + i)
  rf_model <- randomForest::randomForest(
    model_formula,
    data = train_data,
    ntree = ntree_grid[i],
    importance = TRUE
  )
  probability <- predict(
    rf_model,
    newdata = val_data,
    type = "prob"
  )[, "potential_fraud"]
  rf_validation_auc[i] <- as.numeric(pROC::auc(pROC::roc(
    val_data$fraud_bool,
    probability,
    levels = c("good", "potential_fraud"),
    direction = "<",
    quiet = TRUE
  )))
  if (i == 1 || rf_validation_auc[i] > rf_validation_auc[best_rf_index]) {
    best_rf <- rf_model
    best_rf_index <- i
  }
}
rf_val_probability <- adjust_prevalence(
  predict(best_rf, newdata = val_data, type = "prob")[, "potential_fraud"],
  mean(train_data$fraud_bool == "potential_fraud"),
  source_prevalence
)
rf_threshold <- choose_cost_threshold(
  val_data$fraud_bool,
  rf_val_probability
)
rf_test_probability <- predict(
  best_rf,
  newdata = test_data,
  type = "prob"
)[, "potential_fraud"]

knn_features <- rbind(
  train_data[, feature_names, drop = FALSE],
  val_data[, feature_names, drop = FALSE],
  test_data[, feature_names, drop = FALSE]
)
knn_matrix <- stats::model.matrix(~ . - 1, data = knn_features)
train_knn <- knn_matrix[seq_len(nrow(train_data)), , drop = FALSE]
val_knn <- knn_matrix[nrow(train_data) + seq_len(nrow(val_data)), , drop = FALSE]
test_knn <- knn_matrix[
  nrow(train_data) + nrow(val_data) + seq_len(nrow(test_data)), , drop = FALSE
]
knn_center <- colMeans(train_knn)
knn_scale <- apply(train_knn, 2, sd)
knn_scale[is.na(knn_scale) | knn_scale == 0] <- 1
train_knn <- scale(train_knn, center = knn_center, scale = knn_scale)
val_knn <- scale(val_knn, center = knn_center, scale = knn_scale)
test_knn <- scale(test_knn, center = knn_center, scale = knn_scale)

probability_from_knn <- function(prediction) {
  winning_vote <- attr(prediction, "prob")
  ifelse(prediction == "potential_fraud", winning_vote, 1 - winning_vote)
}

k_grid <- c(5, 15, 25, 35, 45, 51)
knn_validation_auc <- numeric(length(k_grid))
knn_predictions <- vector("list", length(k_grid))
for (i in seq_along(k_grid)) {
  knn_predictions[[i]] <- class::knn(
    train = train_knn,
    test = val_knn,
    cl = train_data$fraud_bool,
    k = k_grid[i],
    prob = TRUE
  )
  probability <- probability_from_knn(knn_predictions[[i]])
  knn_validation_auc[i] <- as.numeric(pROC::auc(pROC::roc(
    val_data$fraud_bool,
    probability,
    levels = c("good", "potential_fraud"),
    direction = "<",
    quiet = TRUE
  )))
}
best_k_index <- which.max(knn_validation_auc)
best_k <- k_grid[best_k_index]
knn_val_probability <- adjust_prevalence(
  probability_from_knn(knn_predictions[[best_k_index]]),
  mean(train_data$fraud_bool == "potential_fraud"),
  source_prevalence
)
knn_threshold <- choose_cost_threshold(
  val_data$fraud_bool,
  knn_val_probability
)
knn_test_prediction <- class::knn(
  train = train_knn,
  test = test_knn,
  cl = train_data$fraud_bool,
  k = best_k,
  prob = TRUE
)
knn_test_probability <- probability_from_knn(knn_test_prediction)

summary_test <- rbind(
  evaluate_model(
    "Decision tree",
    test_data$fraud_bool,
    tree_test_probability,
    tree_threshold
  ),
  evaluate_model(
    paste("Random forest (", ntree_grid[best_rf_index], " trees)", sep = ""),
    test_data$fraud_bool,
    rf_test_probability,
    rf_threshold
  ),
  evaluate_model(
    paste0("KNN (k = ", best_k, ")"),
    test_data$fraud_bool,
    knn_test_probability,
    knn_threshold
  )
)
summary_test <- summary_test[order(-summary_test$ROC_AUC), ]
summary_test[] <- lapply(summary_test, function(column) {
  if (is.numeric(column)) round(column, 6) else column
})
summary_test$source_prevalence <- source_prevalence
summary_test$missed_fraud_cost <- missed_fraud_cost
summary_test$false_alarm_cost <- false_alarm_cost
write.csv(
  summary_test,
  "outputs/model_summary_test_set.csv",
  row.names = FALSE
)

cat("\nHeld-out month 7 test results:\n")
print(summary_test, row.names = FALSE)

importance <- randomForest::importance(best_rf, type = 1, scale = FALSE)
importance_data <- data.frame(
  Variable = rownames(importance),
  MeanDecreaseAccuracy = importance[, 1],
  row.names = NULL
)
importance_data <- importance_data[
  order(importance_data$MeanDecreaseAccuracy, decreasing = TRUE),
]
write.csv(
  importance_data,
  "outputs/rf_variable_importance.csv",
  row.names = FALSE
)

top_importance <- head(importance_data, 10)
importance_chart <- ggplot(
  top_importance,
  aes(
    x = reorder(Variable, MeanDecreaseAccuracy),
    y = MeanDecreaseAccuracy
  )
) +
  geom_col(fill = "#1F4E79") +
  coord_flip() +
  labs(
    title = "Random forest: top predictors",
    subtitle = "Permutation importance (mean decrease in accuracy)",
    x = NULL,
    y = "Importance"
  ) +
  theme_minimal(base_size = 12)

ggsave(
  "outputs/rf_variable_importance.png",
  importance_chart,
  width = 8,
  height = 5,
  dpi = 180
)
