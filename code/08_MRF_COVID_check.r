# Macro Random Forest - R Implementation
# This script uses the MacroRF package which is more stable than the Python version

# Clear environment
rm(list = ls())


#get the current script directory - works in both RStudio and command line
script_dir <- tryCatch({
  # Try RStudio API first
  dirname(rstudioapi::getActiveDocumentContext()$path)
}, error = function(e) {
  # When run via Rscript, get from command args
  cmdArgs <- commandArgs(trailingOnly = FALSE)
  fileArg <- cmdArgs[grep("^--file=", cmdArgs)]
  if (length(fileArg) > 0) {
    dirname(sub("^--file=", "", fileArg))
  } else {
    # Fallback to current working directory
    getwd()
  }
})

setwd(file.path(script_dir, ".."))  # project root



# Load required libraries
if (!require("MacroRF")) install.packages("MacroRF")
if (!require("readr")) install.packages("readr")
if (!require("dplyr")) install.packages("dplyr")
library(devtools)
library(MacroRF)
library(readr)
library(dplyr)

cat("--- Loading Data ---\n")

# Load X (features) and y (target)
X <- read_csv("data/X_variables_logdiff.csv")
y <- read_csv("data/gdp_quarterly_logdiff.csv")


#import feature importance csv file
importance <- read_csv("results/elasticnet_feature_importance_unadjusted_COVID.csv")

# select the top first 100 features based on rows
top_n <- 15
selected_features <- importance %>%
  arrange(desc(abs_coefficient)) %>%
  slice(1:top_n) %>%
  pull(feature)

X <- X %>%
  select(all_of(selected_features))
cat(sprintf("✓ Loaded X (features) with %d rows and %d columns\n", nrow(X), ncol(X)))
# Merge data
data <- cbind(y, X)





# Remove rows with NAs
initial_rows <- nrow(data)
data <- na.omit(data)
cat(sprintf("✓ Removed %d rows with NAs. Final shape: %d rows, %d columns\n", 
            initial_rows - nrow(data), nrow(data), ncol(data)))


# Add constant (intercept)
#data$Const <- 1

# Target variable
target_var <- "GDP"


s_vars <- c()
if ("GDP_lag_1" %in% colnames(data)) s_vars <- c(s_vars, "GDP_lag_1")
if ("GDP_lag_2" %in% colnames(data)) s_vars <- c(s_vars, "GDP_lag_2")
if ("GDP_lag_3" %in% colnames(data)) s_vars <- c(s_vars, "GDP_lag_3")
if ("GDP_lag_4" %in% colnames(data)) s_vars <- c(s_vars, "GDP_lag_4")

# Augment S variables with noisy copies for stability
set.seed(42)
for (var in s_vars) {
  noise_level <- 0.01  # 1% noise
  data[[paste0(var, "_noisy")]] <- data[[var]] + rnorm(nrow(data), 0, sd(data[[var]]) * noise_level)
  s_vars <- c(s_vars, paste0(var, "_noisy"))
}

cat(sprintf("Linear Regressors (S): %s\n", paste(s_vars, collapse=", ")))
cat(sprintf("(Added %d noisy augmentations for stability)\n\n", length(s_vars) / 2))

cat(sprintf("Linear Regressors (S): %s\n", paste(s_vars, collapse=", ")))


exclude_vars <- c("Year", "Month", target_var, s_vars)
x_vars <- setdiff(colnames(data), exclude_vars)


# get the rows in data with Year = 2020 (COVID period: Q1-Q4)
data_2020 <- data %>% filter(Year == 2020)
cat(sprintf("✓ Rows with Year 2020 (COVID test period): %d\n", nrow(data_2020)))

# Exclude the rows with Year = 2020 from data for training
data <- data %>% filter(Year != 2020)

#add the rows with Year = 2020 back to the end of data for testing
data <- rbind(data, data_2020)



# MacroRF's random-walk regularisation reads the target from the first column of
# the data, so GDP has to come first (otherwise it would use Year)
data <- data[, c(target_var, setdiff(colnames(data), target_var))]

# Get column positions 
y_pos <- which(colnames(data) == target_var)
s_pos <- which(colnames(data) %in% s_vars)
x_pos <- which(colnames(data) %in% x_vars)

cat(sprintf("\nColumn positions:\n"))
cat(sprintf("  y_pos: %d\n", y_pos))
cat(sprintf("  S_pos: %s (length: %d)\n", paste(s_pos, collapse=","), length(s_pos)))
cat(sprintf("  X_pos: %d positions\n", length(x_pos)))


n_total <- nrow(data)
oos_size <- 4
train_end <- n_total - oos_size

# OOS positions (for the MRF function)
oos_pos <- (train_end + 1):n_total

cat(sprintf("Training: rows 1 to %d (%d samples)\n", train_end, train_end))
cat(sprintf("Test (OOS): rows %d to %d (%d samples)\n", 
            oos_pos[1], oos_pos[length(oos_pos)], length(oos_pos)))


y_test <- data[oos_pos, target_var]

cat(sprintf("\n✓ Out-of-sample size: %d\n", length(oos_pos)))


# ===========================
# HYPERPARAMETER LOOP
# ===========================
# Hyperparameters are chosen on a validation sample: the last 8 quarters of the
# training sample. The test quarters are not used until the final fit below.
val_size <- 8
tuning_data <- data[1:train_end, ]
val_pos <- (train_end - val_size + 1):train_end
y_val <- tuning_data[val_pos, target_var]

# MacroRF standardises the data with all rows, including the out-of-sample ones.
# GDP is set to NA in those rows so that it cannot influence the predictions.
tuning_data[val_pos, target_var] <- NA

cat("--- Testing Hyperparameters ---\n\n")

# Define ranges to test
B_values <- c(30,50)
ridge_values <- c(200,300,500)
mtry_values <- c(0.1, 0.5, 0.9)
quantile_values <- c(0.1, 0.5, 0.8)

best_rmse <- Inf
best_params <- NULL

results <- data.frame()

for (B in B_values) {
  for (ridge in ridge_values) {
    for (mtry in mtry_values) {
      for (quantile in quantile_values) {
        cat(sprintf("Testing B=%d, ridge=%d, mtry=%.1f, quant=%.1f... ", B, ridge, mtry, quantile))
        
        tryCatch({
          set.seed(42)
          model <- MRF(
            data = tuning_data,
            y.pos = y_pos,
            x.pos = x_pos,
            S.pos = s_pos,
            oos.pos = val_pos,
            B = B,
            mtry.frac = mtry,
            fast.rw = TRUE,
            resampling.opt = 2,
            trend.push = 40,
            quantile.rate = quantile,
            ridge.lambda = ridge,
            keep.forest = FALSE,
            printb = FALSE
          )
          
          pred <- model$pred
          error <- y_val - pred
          rmse <- sqrt(mean(error^2))
          mae <- mean(abs(error))
          
          cat(sprintf("RMSE=%.4f, MAE=%.4f\n", rmse, mae))
          
          # Store result
          results <- rbind(results, data.frame(B=B, ridge=ridge, mtry=mtry, quantile=quantile, RMSE=rmse, MAE=mae))
          
          # Update best model
          if (rmse < best_rmse) {
            best_rmse <- rmse
            best_params <- list(B=B, ridge=ridge, mtry=mtry, quantile=quantile)
          }
        }, error = function(e) {
          cat("ERROR\n")
        })
      }
    }
  }
}

cat("\n--- Best Hyperparameters ---\n")
cat(sprintf("B = %d\n", best_params$B))
cat(sprintf("ridge.lambda = %d\n", best_params$ridge))
cat(sprintf("mtry.frac = %.1f\n", best_params$mtry))
cat(sprintf("quantile.rate = %.1f\n", best_params$quantile))
cat(sprintf("Validation RMSE = %.4f\n", best_rmse))

cat("\n--- All Results ---\n")
print(results)

write_csv(results, "results/mrf_validation_results_COVID.csv")

# Refit with the chosen hyperparameters on the full training sample and
# predict the test quarters once
final_data <- data
final_data[oos_pos, target_var] <- NA
set.seed(42)
mrf_model <- MRF(
  data = final_data,
  y.pos = y_pos,
  x.pos = x_pos,
  S.pos = s_pos,
  oos.pos = oos_pos,
  B = best_params$B,
  mtry.frac = best_params$mtry,
  fast.rw = TRUE,
  resampling.opt = 2,
  trend.push = 40,
  quantile.rate = best_params$quantile,
  ridge.lambda = best_params$ridge,
  keep.forest = FALSE,
  printb = FALSE
)
y_pred <- mrf_model$pred
cat(sprintf("Test RMSE = %.4f\n", sqrt(mean((y_test - y_pred)^2))))

# Save the predictions and true values
output <- data.frame(True=y_test, MRF_Predicted=y_pred)
write_csv(output, "results/logdiff_predictions_COVID.csv")


#calculate the real GDP values from log differences
last_gdp_value = 904760  # Replace with the actual last known GDP value

log_last_gdp <- log(last_gdp_value)

#create an empty vector to store the predicted GDP values
predicted_gdp <- c()
for (i in 1:nrow(output)) {
  log_pred <- log_last_gdp + output$MRF_Predicted[i]/100
  gdp_pred <- exp(log_pred)
  predicted_gdp <- c(predicted_gdp, gdp_pred)
  log_last_gdp <- log_pred
}

#open the predictions_unadjusted.csv file
predictions_unadjusted <- read_csv("results/predictions_unadjusted_COVID.csv")

#add the predicted_gdp column to the predictions_unadjusted dataframe
predictions_unadjusted$MRF_Predicted_GDP <- predicted_gdp
#save the predictions_unadjusted dataframe
write_csv(predictions_unadjusted, "results/predictions_unadjusted_COVID.csv")
cat("\nPredictions saved to results/logdiff_predictions_COVID.csv and results/predictions_unadjusted_COVID.csv\n")